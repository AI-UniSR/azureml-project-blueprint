"""
ResNet-50 on Imagenette (~1.5 GB of full-size JPEGs) - a realistic GPU + data pipeline test.

Besides accuracy, it measures where time goes:
  - images_per_sec : end-to-end training throughput
  - data_wait_pct  : % of step time spent waiting for the DataLoader
                     (high -> CPU/storage bottleneck, not GPU; add vCPUs or use `download` mode)
  - gpu_mem_max_gb : peak GPU memory

Container-aware: the DataLoader worker count follows the container's CPU limit (cgroup),
not the host's core count, and the script warns if /dev/shm looks too small.

The Tesla T4 (Turing, sm_75) has no bf16, so mixed precision runs in fp16 with GradScaler,
which is what torch.autocast picks by default on CUDA.
"""
import argparse
import os
import shutil
import time

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def available_cpus():
    """CPUs this container may actually use.

    os.cpu_count() returns the HOST's cores. A container can be limited by a CPU
    quota (cgroup), which can be far lower - starting one worker per host core
    would then just get throttled.
    """
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    v2 = _read("/sys/fs/cgroup/cpu.max")                      # cgroup v2: "<quota> <period>" or "max <period>"
    if v2 and not v2.startswith("max"):
        quota, period = v2.split()
        return max(1, min(n, int(quota) // int(period)))
    q, p = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")  # v1
    if q and p and int(q) > 0:
        return max(1, min(n, int(q) // int(p)))
    return n


def memory_limit_gb():
    """Container memory limit, or None if unlimited."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        v = _read(path)
        if v and v != "max" and int(v) < 1 << 60:  # v1 reports a huge number when unlimited
            return int(v) / 1024**3
    return None


def shm_gb():
    try:
        return shutil.disk_usage("/dev/shm").total / 1024**3
    except OSError:
        return 0.0


def resource_report():
    print("=" * 60)
    print(f"PyTorch {torch.__version__} | torchvision {torchvision.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU[{i}] {p.name} | {p.total_memory / 1024**3:.1f} GB")
    mem = memory_limit_gb()
    print(f"CPU: node cores={os.cpu_count()} | usable by this container={available_cpus()}")
    print(f"Memory limit: {f'{mem:.1f} GB' if mem else 'none (whole node)'}")
    print(f"/dev/shm size: {shm_gb():.2f} GB")
    print("=" * 60)
    os.system("nvidia-smi || echo 'nvidia-smi not found'")


def find_root(data_dir):
    """Folder holding train/ and val/: data_dir itself, or its only subfolder that has a train/ inside.

    The dataset name is not hardcoded: an asset whose root is a single wrapper folder
    (e.g. imagenette2/train) works as well as one with train/ at the top.
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(
            f"Dataset folder {data_dir} does not exist inside the container. If it is a folder on the VM's disk, "
            "run prepare_data_job_t4.yml first and check that resources.docker_args passes it into the container."
        )
    if os.path.isdir(os.path.join(data_dir, "train")):
        return data_dir
    subs = [os.path.join(data_dir, d) for d in sorted(os.listdir(data_dir))
            if os.path.isdir(os.path.join(data_dir, d, "train"))]
    if len(subs) == 1:
        return subs[0]
    raise FileNotFoundError(
        f"Expected train/ in {data_dir} or in exactly one of its subfolders, "
        f"found {len(subs)} candidates: {subs or os.listdir(data_dir)}"
    )


def build_model(num_classes, pretrained):
    if pretrained:
        # torchvision downloads the ImageNet weights (~100 MB) from download.pytorch.org
        # at job start and checks them against the hash in the filename.
        try:
            model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.DEFAULT)
        except Exception as e:
            raise RuntimeError(
                f"Could not download pretrained weights from download.pytorch.org ({e}). "
                "Check outbound access from the compute, or run with --pretrained 0."
            ) from e
        print("Loaded pretrained weights from download.pytorch.org")
    else:
        model = torchvision.models.resnet50(weights=None)
        print("Training from scratch (random init)")
    # Replace the 1000-class ImageNet head with one for our classes
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", default="./outputs")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--pretrained", type=int, default=1, help="1 = fine-tune ImageNet weights, 0 = from scratch")
    p.add_argument("--num_workers", type=int, default=-1,
                   help="-1 = usable CPUs minus 1 (leaves one core for the main training process)")
    p.add_argument("--prefetch_factor", type=int, default=2,
                   help="Batches each worker keeps ready. In-flight batches = workers x prefetch_factor")
    p.add_argument("--register_model_name", default="",
                   help="If set, the best checkpoint is logged with MLflow and registered under Models with this name")
    args = p.parse_args()

    resource_report()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    torch.backends.cudnn.benchmark = True
    workers = max(1, available_cpus() - 1) if args.num_workers < 0 else args.num_workers

    # Batches waiting in /dev/shm: workers x prefetch_factor, each float32 [B, 3, H, W].
    if workers > 0:
        batch_gb = args.batch_size * 3 * args.img_size**2 * 4 / 1024**3
        need_gb = workers * args.prefetch_factor * batch_gb
        print(f"DataLoader: {workers} workers x prefetch {args.prefetch_factor} x {batch_gb * 1024:.0f} MB/batch "
              f"~= {need_gb:.1f} GB of /dev/shm (available {shm_gb():.1f} GB)")
        if need_gb > 0.8 * shm_gb():
            print("WARNING: shared memory may run out (Bus error / DataLoader worker killed). "
                  "Lower --prefetch_factor / --num_workers / --batch_size, or raise shm_size.")

    root = find_root(args.data_dir)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    train_tf = T.Compose([T.RandomResizedCrop(args.img_size), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(mean, std)])
    val_tf = T.Compose([T.Resize(int(args.img_size * 1.14)), T.CenterCrop(args.img_size),
                        T.ToTensor(), T.Normalize(mean, std)])
    train_ds = torchvision.datasets.ImageFolder(os.path.join(root, "train"), train_tf)
    val_ds = torchvision.datasets.ImageFolder(os.path.join(root, "val"), val_tf)
    print(f"Train: {len(train_ds)} imgs | Val: {len(val_ds)} imgs | Classes: {len(train_ds.classes)}")

    dl_kw = dict(num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    if workers > 0:
        dl_kw["prefetch_factor"] = args.prefetch_factor
    train_dl = torch.utils.data.DataLoader(train_ds, args.batch_size, shuffle=True, drop_last=True, **dl_kw)
    val_dl = torch.utils.data.DataLoader(val_ds, args.batch_size * 2, shuffle=False, **dl_kw)

    model = build_model(len(train_ds.classes), bool(args.pretrained)).to(device)
    model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr,
                                                total_steps=args.epochs * len(train_dl))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mlflow.log_params({**vars(args), "num_workers_used": workers, "device": str(device),
                       "gpu_name": torch.cuda.get_device_name(0) if use_amp else "none",
                       "train_images": len(train_ds)})

    ckpt_path = os.path.join(args.output_dir, "resnet50_imagenette.pt")
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_epoch = time.time()
        data_wait, seen, loss_sum, correct = 0.0, 0, 0.0, 0
        t_data = time.time()
        for x, y in train_dl:
            data_wait += time.time() - t_data
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sched.step()
            loss_sum += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            seen += x.size(0)
            t_data = time.time()
        epoch_time = time.time() - t_epoch

        model.eval()
        v_correct, v_total = 0, 0
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=use_amp):
            for x, y in val_dl:
                x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
                y = y.to(device, non_blocking=True)
                v_correct += (model(x).argmax(1) == y).sum().item()
                v_total += y.size(0)
        val_acc = v_correct / v_total

        metrics = {
            "train_loss": loss_sum / seen,
            "train_acc": correct / seen,
            "val_acc": val_acc,
            "epoch_time_sec": epoch_time,
            "images_per_sec": seen / epoch_time,
            "data_wait_pct": 100 * data_wait / epoch_time,
        }
        if use_amp:
            metrics["gpu_mem_max_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        mlflow.log_metrics(metrics, step=epoch)
        print(f"Epoch {epoch}/{args.epochs} " + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

        if val_acc > best_acc:
            best_acc = val_acc
            os.makedirs(args.output_dir, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "classes": train_ds.classes}, ckpt_path)

    mlflow.log_metric("best_val_acc", best_acc)
    print(f"Best val acc: {best_acc:.4f}")

    # Registered from here, not through a job output: works the same on every runtime (output registration
    # does not work on the attached VM's runtime), and no rw_mount output adds a second
    # blob mount to the data comparison.
    if args.register_model_name and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["state_dict"])
        mlflow.pytorch.log_model(model.cpu(), "model", registered_model_name=args.register_model_name,
                                 metadata={"classes": ckpt["classes"], "best_val_acc": best_acc})
        print(f"Registered the best checkpoint (val acc {best_acc:.4f}) as model '{args.register_model_name}'")


if __name__ == "__main__":
    main()
 