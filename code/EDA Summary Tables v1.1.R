# ============================================================
# SKINCARE REVIEW TRIAGE PROJECT
# Exploratory Data Analysis - Summary Tables v1.1
# Cleaned reviews; product-level split
# ============================================================

library(here)
library(arrow)
library(dplyr)
library(tidyr)
library(readr)
library(purrr)
library(stringr)

Final_Project <- here::here()
summary_output_dir <- file.path(Final_Project, 'output/tables_clean')

# 1. Load and validate cleaned data
summary_reviews <- read_parquet(file.path(
  Final_Project, 'data/clean/reviews_clean.parquet'))
stopifnot(all(c('final_test', 'product_id', 'brand', 'text') %in%
                names(summary_reviews)))
stopifnot(all(summary_reviews$final_test %in% c(0, 1)))
stopifnot(all(!is.na(summary_reviews$product_id)),
          all(trimws(as.character(summary_reviews$product_id)) != ''))
summary_train <- filter(summary_reviews, final_test == 0)
summary_test <- filter(summary_reviews, final_test == 1)
stopifnot(nrow(summary_train) > 0, nrow(summary_test) > 0,
          nrow(summary_train) + nrow(summary_test) == nrow(summary_reviews))
overlap <- intersect(unique(summary_train$product_id),
                     unique(summary_test$product_id))
stopifnot(length(overlap) == 0)
if (nrow(summary_test) != 4567 || n_distinct(summary_test$product_id) != 13) {
  warning('Test counts differ from the previously reported split; verify dataset version.')
}
dir.create(summary_output_dir, recursive = TRUE, showWarnings = FALSE)
write_summary <- function(x, filename) {
  write_csv(x, file.path(summary_output_dir, filename), na = '')
}

# 2. Split validation
summary_split <- summary_reviews %>%
  mutate(Dataset = if_else(final_test == 0, 'Train', 'Test')) %>%
  group_by(Dataset) %>%
  summarise(Reviews = n(), Products = n_distinct(product_id),
            .groups = 'drop') %>%
  mutate(Share = Reviews / sum(Reviews), Product_Overlap = length(overlap))
print(summary_split)
write_summary(summary_split, 'split_validation.csv')

# 3. Variable-level descriptive statistics
create_summary_table <- function(data) {
  map_dfr(names(data), function(var_name) {
    x <- data[[var_name]]
    variable_type <- case_when(
      is.list(x) ~ 'Nested/List',
      var_name %in% c('product_id', 'source_url') ~ 'Identifier',
      var_name %in% c('text', 'text_raw', 'messages') ~ 'Text',
      var_name %in% c('final_test', 'neg', 'free_sample',
        'mentions_skin_type', 'mentions_reaction', 'mentions_price',
        'mentions_return') ~ 'Categorical',
      is.numeric(x) ~ 'Numerical',
      is.logical(x) ~ 'Logical',
      is.character(x) | is.factor(x) ~ 'Categorical',
      TRUE ~ 'Other'
    )
    if (is.list(x)) {
      missing <- vapply(x, function(z) {
        is.null(z) || length(z) == 0 || all(is.na(z))
      }, logical(1))
    } else {
      missing <- is.na(x)
      if (is.character(x) || is.factor(x)) {
        missing <- missing | trimws(as.character(x)) == ''
      }
    }
    valid <- x[!missing]
    result <- tibble(
      Variable = var_name, R_Class = paste(class(x), collapse = ', '),
      Variable_Type = variable_type, Total_N = length(x),
      Nonmissing_N = sum(!missing), Missing_N = sum(missing),
      Missing_Pct = round(100 * mean(missing), 2),
      Unique_Values = length(unique(valid)),
      Mean = NA_real_, SD = NA_real_, Min = NA_real_, Q25 = NA_real_,
      Median = NA_real_, Q75 = NA_real_, Max = NA_real_,
      Mode = NA_character_, Mode_Count = NA_integer_, Mode_Pct = NA_real_,
      Mean_Text_Length = NA_real_, Median_Text_Length = NA_real_,
      Min_Text_Length = NA_real_, Max_Text_Length = NA_real_
    )
    if (variable_type == 'Numerical') {
      valid <- valid[is.finite(valid)]
      if (length(valid) > 0) {
        result$Mean <- mean(valid)
        result$SD <- sd(valid)
        result$Min <- min(valid)
        result$Q25 <- unname(quantile(valid, .25))
        result$Median <- median(valid)
        result$Q75 <- unname(quantile(valid, .75))
        result$Max <- max(valid)
      }
    }
    if (variable_type %in% c('Categorical', 'Logical') && length(valid) > 0) {
      frequencies <- sort(table(as.character(valid)), decreasing = TRUE)
      result$Mode <- names(frequencies)[1]
      result$Mode_Count <- as.integer(frequencies[1])
      result$Mode_Pct <- round(100 * frequencies[1] / length(valid), 2)
    }
    if (variable_type == 'Text' && length(valid) > 0) {
      text_lengths <- nchar(as.character(valid))
      result$Mean_Text_Length <- mean(text_lengths)
      result$Median_Text_Length <- median(text_lengths)
      result$Min_Text_Length <- min(text_lengths)
      result$Max_Text_Length <- max(text_lengths)
    }
    result
  }) %>% mutate(across(where(is.numeric), ~ round(.x, 3)))
}

# 4. Training and test summaries
# Test statistics are descriptive only, not for model selection.
train_summary <- create_summary_table(summary_train)
test_summary <- create_summary_table(summary_test)
write_summary(train_summary, 'train_summary_statistics.csv')
write_summary(test_summary, 'test_summary_statistics.csv')

# 5. Combine cleaned consumer reviews and standardize brands
combined_data <- bind_rows(
  summary_train %>% mutate(Dataset = 'Train'),
  summary_test %>% mutate(Dataset = 'Test')
) %>% mutate(
  brand = str_to_upper(str_squish(brand)),
  brand = if_else(is.na(brand) | brand == '', 'UNKNOWN', brand),
  Has_Review_Text = !is.na(text) & str_trim(text) != ''
)

# 6. Review text by brand (all rows are consumer reviews)
text_by_brand <- combined_data %>% group_by(brand) %>% summarise(
  Total_Consumer_Reviews = n(),
  Train_Reviews = sum(Dataset == 'Train'),
  Test_Reviews = sum(Dataset == 'Test'),
  Consumer_Review_Text = sum(Has_Review_Text),
  Train_Review_Text = sum(Has_Review_Text & Dataset == 'Train'),
  Test_Review_Text = sum(Has_Review_Text & Dataset == 'Test'),
  Pct_Reviews_With_Text = round(100 * Consumer_Review_Text / Total_Consumer_Reviews, 2),
  .groups = 'drop'
) %>% mutate(
  Pct_of_All_Review_Text = if (sum(Consumer_Review_Text) > 0) {
    round(100 * Consumer_Review_Text / sum(Consumer_Review_Text), 2)
  } else { NA_real_ }
) %>% arrange(desc(Consumer_Review_Text), desc(Total_Consumer_Reviews))
write_summary(text_by_brand, 'text_messages_by_brand.csv')

# 7. Non-Clinique consumer reviews
non_clinique_reviews <- text_by_brand %>% filter(
  brand != 'CLINIQUE', brand != 'UNKNOWN', Consumer_Review_Text > 0)
write_summary(non_clinique_reviews, 'non_clinique_reviews.csv')
cat('Other known brands with review text:', nrow(non_clinique_reviews), '\n')
cat('Reviews with text from other known brands:',
    sum(non_clinique_reviews$Consumer_Review_Text), '\n')

# 8. Brand concentration
brand_concentration <- text_by_brand %>% summarise(
  Total_Known_Brands = sum(brand != 'UNKNOWN'),
  Known_Brands_With_Reviews = sum(brand != 'UNKNOWN' & Consumer_Review_Text > 0),
  Total_Review_Text = sum(Consumer_Review_Text),
  Clinique_Review_Text = sum(Consumer_Review_Text[brand == 'CLINIQUE']),
  Non_Clinique_Review_Text = sum(Consumer_Review_Text[brand != 'CLINIQUE' & brand != 'UNKNOWN']),
  Unknown_Brand_Review_Text = sum(Consumer_Review_Text[brand == 'UNKNOWN']),
  Clinique_Pct = if_else(Total_Review_Text > 0,
    round(100 * Clinique_Review_Text / Total_Review_Text, 2), NA_real_)
)
write_summary(brand_concentration, 'brand_concentration.csv')

# 9. Display results
if (interactive()) {
  View(train_summary)
  View(test_summary)
  View(text_by_brand)
  View(non_clinique_reviews)
  View(brand_concentration)
}
print(brand_concentration)
message('Summary Tables v1.1 finished. Output: ', summary_output_dir)
print(list.files(summary_output_dir))
