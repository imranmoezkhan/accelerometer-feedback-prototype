# Starter data loader for the pre-interview technical task.
#
# Reads one participant's Parquet file (raw 100 Hz wrist accelerometer
# signal plus reference labels) into a data.table.
#
# Requirements: install.packages(c("arrow", "data.table"))
#
# Usage:
#   source("load_data.R")
#   dt <- load_participant("P001.parquet")
#   summarise_participant(dt, "P001")

library(arrow)
library(data.table)

LABELS <- c("sleep", "sedentary", "light", "moderate-vigorous")

load_participant <- function(path, columns = NULL) {
  # columns: optional character vector, e.g. c("timestamp", "x", "y", "z")
  dt <- if (is.null(columns)) {
    read_parquet(path)
  } else {
    read_parquet(path, col_select = tidyselect::all_of(columns))
  }
  setDT(dt)
  if ("timestamp" %in% names(dt)) {
    # Timestamps are the participant's local clock time, stored with a UTC tag.
    # Keep the tag as UTC so clock times print as recorded (do not convert).
    attr(dt$timestamp, "tzone") <- "UTC"
    setorder(dt, timestamp)
  }
  if ("ground_truth_label" %in% names(dt)) {
    dt[, ground_truth_label := factor(ground_truth_label, levels = LABELS)]
  }
  dt[]
}

summarise_participant <- function(dt, name = "") {
  rng <- range(dt$timestamp)
  hrs <- as.numeric(difftime(rng[2], rng[1], units = "hours"))
  cat(sprintf("%s: %s samples, %s to %s (%.1f h)\n", name,
              format(nrow(dt), big.mark = ","),
              format(rng[1], "%Y-%m-%d %H:%M:%S"),
              format(rng[2], "%Y-%m-%d %H:%M:%S"), hrs))
  if ("ground_truth_label" %in% names(dt)) {
    cat("Minutes per label (NA = no label):\n")
    print(round(table(dt$ground_truth_label, useNA = "always") / 100 / 60, 1))
  }
  invisible(NULL)
}
