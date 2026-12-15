# Install the R packages used in interactive sessions (called by setup.sh). Only the missing ones are installed.

# Add your packages here
packages <- c("argparse", "readr", "dplyr", "ggplot2", "dcurves", "jsonlite", "reticulate")

# setup.sh creates this folder and registers it in ~/.Renviron
lib <- "/home/azureuser/r-packages"
installed <- installed.packages()
to_install <- setdiff(packages, rownames(installed))

# reticulate (the R -> Python bridge) must be >= 1.26
if ("reticulate" %in% rownames(installed) && packageVersion("reticulate") < "1.26") {
  to_install <- c(to_install, "reticulate")
}

# ragg draws the plots of notebooks and ggsave(). Some compute instances ship a copy compiled for an older R:
# plots then fail with "Graphics API version mismatch", and the R kernel restarts at every cell. Compile it again.
if ("ragg" %in% rownames(installed)) {
  minor_version <- function(version) sub("\\.[0-9]+$", "", as.character(version))   # 4.5.1 -> 4.5
  if (minor_version(installed["ragg", "Built"]) != minor_version(getRversion())) {
    to_install <- c(to_install, "ragg")
  }
}

if (length(to_install) > 0) {
  install.packages(to_install, lib = lib, repos = "https://cloud.r-project.org")
}

# install.packages() only prints a warning when a package fails: load them all and draw a plot to be sure
for (p in packages) suppressPackageStartupMessages(library(p, character.only = TRUE))
invisible(suppressMessages(ggsave(tempfile(fileext = ".png"), ggplot(), width = 2, height = 2)))
cat("R is ready. Installed now:", if (length(to_install) > 0) to_install else "nothing", "\n")
