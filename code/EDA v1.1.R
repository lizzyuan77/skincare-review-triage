# ==================================================
# Econometrics I - Final Project
# Exploratory Data Analysis (EDA)
# ==================================================

library(here)
library(arrow)
library(dplyr)
library(ggplot2)
library(tidyr)
library(scales)

# Base directory
Final_Project <- here::here()

# Import cleaned datasets
reviews_clean <- read_parquet(
  file.path(Final_Project, "data/clean/reviews_clean.parquet")
)

products <- read.csv(
  file.path(Final_Project, "data/clean/products.csv")
)

# Separate training and test datasets
train_data <- reviews_clean %>%
  filter(hf_split == "train")

test_data <- reviews_clean %>%
  filter(hf_split == "test")