# =============================================================================
# LIVER DISEASE PREDICTION - VISUALIZATION FOCUSED VERSION (FIXED)
# =============================================================================

# Clear workspace
rm(list = ls())
gc()

# Set working directory to a location with write permissions
tryCatch({
  setwd("C:/Users/YourUserName/Documents")
}, error = function(e) {
  setwd(tempdir())  # Fallback to temp directory
})
cat("Working directory:", getwd(), "\n")

# Install required packages if needed
required_packages <- c("tidyverse", "caret", "randomForest", "xgboost", "ggplot2", 
                       "patchwork", "pROC", "smotefamily", "glmnet", "e1071", 
                       "kernlab", "gbm")

new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) {
  cat("Installing packages:", paste(new_packages, collapse = ", "), "\n")
  install.packages(new_packages)
}

# Load required libraries
library(tidyverse)
library(caret)
library(randomForest)
library(xgboost)
library(ggplot2)
library(patchwork)
library(pROC)
library(smotefamily)
library(glmnet)
library(e1071)
library(kernlab)
library(gbm)

# Set seed for reproducibility
set.seed(123)

cat("=== LIVER DISEASE PREDICTION WITH COMPREHENSIVE VISUALIZATIONS ===\n\n")

# =============================================================================
# STEP 1: LOAD AND EXPLORE DATASET
# =============================================================================

cat("1. LOADING AND EXPLORING LIVER DISEASE DATASET...\n")

# Load your dataset
data <- read_csv("C:/rminiproject/indian_liver_patient.csv")

# Basic data info
cat("Dataset dimensions:", dim(data), "\n")
cat("Column names:", names(data), "\n")

# =============================================================================
# STEP 2: DATA CLEANING
# =============================================================================

cat("\n2. DATA CLEANING AND PREPROCESSING...\n")

clean_liver_data <- function(df) {
  cleaned_df <- df
  
  # Convert target to binary (1 = disease, 2 = no disease -> 1/0)
  if("Dataset" %in% names(cleaned_df)) {
    cleaned_df$Dataset <- ifelse(cleaned_df$Dataset == 1, 1, 0)
  }
  
  # Convert Gender to numeric
  if ("Gender" %in% names(cleaned_df)) {
    cleaned_df$Gender <- ifelse(tolower(cleaned_df$Gender) == "male", 1, 0)
  }
  
  # Handle missing values
  numeric_cols <- names(cleaned_df)[sapply(cleaned_df, is.numeric)]
  for(col in numeric_cols) {
    if(any(is.na(cleaned_df[[col]]))) {
      cleaned_df[[col]][is.na(cleaned_df[[col]])] <- median(cleaned_df[[col]], na.rm = TRUE)
    }
  }
  
  cleaned_df <- cleaned_df[complete.cases(cleaned_df), ]
  cleaned_df$Dataset <- as.factor(cleaned_df$Dataset)
  
  cat("Final cleaned data dimensions:", dim(cleaned_df), "\n")
  cat("Class distribution:", table(cleaned_df$Dataset), "\n")
  
  return(cleaned_df)
}

cleaned_data <- clean_liver_data(data)

# =============================================================================
# STEP 3: CREATE COMPREHENSIVE VISUALIZATIONS
# =============================================================================

cat("\n3. CREATING COMPREHENSIVE VISUALIZATIONS...\n")

# Function to create all visualizations
create_visualizations <- function(df) {
  plots <- list()
  
  # 1. Class Distribution Pie Chart
  class_counts <- table(df$Dataset)
  pie_data <- data.frame(
    Class = c("No Disease (0)", "Disease (1)"),
    Count = as.numeric(class_counts),
    Percentage = round(as.numeric(class_counts) / sum(class_counts) * 100, 1)
  )
  
  plots$pie_chart <- ggplot(pie_data, aes(x = "", y = Count, fill = Class)) +
    geom_bar(stat = "identity", width = 1) +
    coord_polar("y", start = 0) +
    geom_text(aes(label = paste0(Count, "\n(", Percentage, "%)")), 
              position = position_stack(vjust = 0.5)) +
    labs(title = "Liver Disease Class Distribution") +
    theme_void() +
    scale_fill_manual(values = c("No Disease (0)" = "#2E86AB", "Disease (1)" = "#A23B72"))
  
  # 2. Class Distribution Bar Chart
  plots$bar_chart <- ggplot(df, aes(x = Dataset, fill = Dataset)) +
    geom_bar(alpha = 0.8) +
    geom_text(stat = 'count', aes(label = after_stat(count)), vjust = -0.5) +
    labs(title = "Liver Disease Cases Distribution",
         x = "Disease Status (0 = No Disease, 1 = Disease)",
         y = "Number of Cases") +
    theme_minimal() +
    scale_fill_manual(values = c("0" = "#2E86AB", "1" = "#A23B72"))
  
  # 3. Feature Distributions
  numeric_features <- names(df)[sapply(df, is.numeric)]
  numeric_features <- setdiff(numeric_features, "Dataset")
  
  if(length(numeric_features) > 0) {
    # Create boxplots for top 4 features
    top_features <- head(numeric_features, 4)
    
    for(feature in top_features) {
      plots[[paste0("boxplot_", feature)]] <- 
        ggplot(df, aes_string(x = "Dataset", y = feature, fill = "Dataset")) +
        geom_boxplot(alpha = 0.7) +
        labs(title = paste("Distribution of", feature, "by Disease Status"),
             x = "Disease Status",
             y = feature) +
        theme_minimal() +
        scale_fill_manual(values = c("0" = "#2E86AB", "1" = "#A23B72")) +
        theme(legend.position = "none")
    }
    
    # 4. Correlation Heatmap
    numeric_df <- df[, numeric_features]
    cor_matrix <- cor(numeric_df, use = "complete.obs")
    
    cor_df <- reshape2::melt(cor_matrix)
    plots$correlation_heatmap <- ggplot(cor_df, aes(Var1, Var2, fill = value)) +
      geom_tile() +
      scale_fill_gradient2(low = "blue", high = "red", mid = "white", 
                           midpoint = 0, limit = c(-1, 1)) +
      labs(title = "Feature Correlation Heatmap",
           x = "", y = "", fill = "Correlation") +
      theme_minimal() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1))
  }
  
  return(plots)
}

# Generate initial visualizations
initial_plots <- create_visualizations(cleaned_data)

# Display initial plots
cat("Displaying initial data visualizations...\n")
for(plot_name in names(initial_plots)) {
  cat("Showing:", plot_name, "\n")
  print(initial_plots[[plot_name]])
  cat("Press [Enter] to continue...\n")
  readline()
}

# =============================================================================
# STEP 4: SIMPLE MODEL TRAINING FOR VISUALIZATION
# =============================================================================

cat("\n4. TRAINING MODELS FOR PERFORMANCE VISUALIZATIONS...\n")

# Simple train-test split
set.seed(123)
train_index <- createDataPartition(cleaned_data$Dataset, p = 0.7, list = FALSE)
train_data <- cleaned_data[train_index, ]
test_data <- cleaned_data[-train_index, ]

cat("Training set size:", nrow(train_data), "\n")
cat("Test set size:", nrow(test_data), "\n")

# Train a simple Random Forest for feature importance
cat("Training Random Forest for feature importance...\n")
rf_model <- randomForest(Dataset ~ ., data = train_data, ntree = 50, importance = TRUE)

# Train a few other models for comparison
models <- list()
models$rf <- rf_model

# Logistic Regression
tryCatch({
  models$logistic <- train(Dataset ~ ., data = train_data, method = "glm", 
                           family = "binomial", trControl = trainControl(method = "none"))
}, error = function(e) cat("Logistic regression failed:", e$message, "\n"))

# =============================================================================
# STEP 5: MODEL PERFORMANCE VISUALIZATIONS
# =============================================================================

cat("\n5. CREATING MODEL PERFORMANCE VISUALIZATIONS...\n")

# Create performance visualizations
create_model_visualizations <- function(models, test_data) {
  plots <- list()
  
  # Evaluate models and collect results
  results <- data.frame()
  
  for(model_name in names(models)) {
    model <- models[[model_name]]
    predictions <- predict(model, test_data)
    
    cm <- confusionMatrix(predictions, test_data$Dataset)
    
    model_results <- data.frame(
      Model = model_name,
      Accuracy = round(cm$overall["Accuracy"], 3),
      Precision = round(cm$byClass["Precision"], 3),
      Recall = round(cm$byClass["Recall"], 3),
      F1_Score = round(cm$byClass["F1"], 3)
    )
    results <- rbind(results, model_results)
  }
  
  # 1. Accuracy Comparison
  plots$accuracy_comparison <- ggplot(results, aes(x = reorder(Model, Accuracy), y = Accuracy, fill = Model)) +
    geom_col(alpha = 0.8) +
    geom_text(aes(label = Accuracy), hjust = -0.2, size = 4) +
    coord_flip() +
    labs(title = "Model Accuracy Comparison",
         x = "Model", y = "Accuracy") +
    theme_minimal() +
    ylim(0, 1) +
    theme(legend.position = "none")
  
  # 2. Performance Metrics Radar (Bar chart alternative)
  metrics_long <- results %>%
    select(Model, Accuracy, Precision, Recall, F1_Score) %>%
    pivot_longer(cols = -Model, names_to = "Metric", values_to = "Value")
  
  plots$metrics_radar <- ggplot(metrics_long, aes(x = Metric, y = Value, fill = Model)) +
    geom_bar(stat = "identity", position = "dodge", alpha = 0.8) +
    labs(title = "Model Performance Metrics Comparison",
         x = "Metric", y = "Score") +
    theme_minimal() +
    ylim(0, 1)
  
  # 3. Feature Importance from Random Forest
  if("rf" %in% names(models)) {
    importance_data <- importance(models$rf)
    imp_df <- data.frame(
      Feature = rownames(importance_data),
      Importance = importance_data[, "MeanDecreaseGini"]
    ) %>% 
      arrange(desc(Importance)) %>%
      head(10)
    
    plots$feature_importance <- ggplot(imp_df, aes(x = reorder(Feature, Importance), y = Importance)) +
      geom_col(fill = "#4ECDC4", alpha = 0.8) +
      coord_flip() +
      labs(title = "Top 10 Most Important Features for Liver Disease Prediction",
           x = "Feature", y = "Importance") +
      theme_minimal() +
      geom_text(aes(label = round(Importance, 1)), hjust = -0.2, size = 3)
  }
  
  return(list(plots = plots, results = results))
}

# Generate model visualizations
model_viz <- create_model_visualizations(models, test_data)

# Display model performance plots
cat("Displaying model performance visualizations...\n")
for(plot_name in names(model_viz$plots)) {
  cat("Showing:", plot_name, "\n")
  print(model_viz$plots[[plot_name]])
  cat("Press [Enter] to continue...\n")
  readline()
}

# =============================================================================
# STEP 6: SAVE VISUALIZATIONS (WITH ERROR HANDLING)
# =============================================================================

cat("\n6. SAVING VISUALIZATIONS...\n")

# Function to safely save plots
safe_save_plot <- function(plot_obj, filename) {
  tryCatch({
    ggsave(filename, plot_obj, width = 10, height = 8, dpi = 300)
    cat("Successfully saved:", filename, "\n")
    return(TRUE)
  }, error = function(e) {
    cat("Failed to save", filename, ":", e$message, "\n")
    return(FALSE)
  })
}

# Save all plots from initial visualizations
cat("Saving initial data visualizations...\n")
for(plot_name in names(initial_plots)) {
  filename <- paste0("data_", plot_name, ".png")
  safe_save_plot(initial_plots[[plot_name]], filename)
}

# Save model performance plots
cat("Saving model performance visualizations...\n")
for(plot_name in names(model_viz$plots)) {
  filename <- paste0("model_", plot_name, ".png")
  safe_save_plot(model_viz$plots[[plot_name]], filename)
}

# =============================================================================
# STEP 7: DISPLAY RESULTS IN CONSOLE
# =============================================================================

cat("\n7. FINAL RESULTS SUMMARY\n")
cat("==================================================\n")

cat("DATASET SUMMARY:\n")
cat("- Total cases:", nrow(cleaned_data), "\n")
cat("- Disease cases (1):", sum(cleaned_data$Dataset == "1"), "\n")
cat("- No disease cases (0):", sum(cleaned_data$Dataset == "0"), "\n")
cat("- Disease prevalence:", round(mean(cleaned_data$Dataset == "1") * 100, 1), "%\n\n")

cat("MODEL PERFORMANCE:\n")
if(exists("model_viz") && !is.null(model_viz$results)) {
  print(model_viz$results)
}

cat("\nFEATURE IMPORTANCE (Top 5):\n")
if("rf" %in% names(models)) {
  importance_data <- importance(models$rf)
  imp_df <- data.frame(
    Feature = rownames(importance_data),
    Importance = round(importance_data[, "MeanDecreaseGini"], 2)
  ) %>% 
    arrange(desc(Importance)) %>%
    head(5)
  print(imp_df)
}

cat("\n==================================================\n")
cat("ANALYSIS COMPLETE!\n")
cat("Check your working directory for saved visualizations:\n")
cat("Working directory:", getwd(), "\n")

# List files in current directory
cat("\nFiles in current directory:\n")
print(list.files(pattern = "\\.png$"))

cat("\nKEY INSIGHTS:\n")
cat("1. Class distribution shows data balance/imbalance\n")
cat("2. Feature importance reveals key predictors\n")
cat("3. Model comparison helps select best algorithm\n")
cat("4. Correlation heatmap shows feature relationships\n")