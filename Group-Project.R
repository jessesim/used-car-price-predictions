library(caret)
library(forecast)
library(leaps)
library(randomForest)

# Loading and cleaning data 
cars_data <- read.csv("USA_cars_datasets.csv")

# Creating "car_age" variable. This allows the model to more easily make predictions based on how long it's been since manufacturing.  
cars_data$car_age <- 2020 - cars_data$year #2020 was the year the USA Cars data was collected

# Dropping "brand" (leaving brand included in the dataset causes multicollinearity between brand and model) and other non relevant variables
drop_cols <- c("vin", "lot", "country", "year", "condition", "brand", "X", "Unnamed..0")
cars_data <- cars_data[ , !(names(cars_data) %in% drop_cols)]

# Filter out $0 cars to prevent skewed data
cars_data <- cars_data[cars_data$price > 0, ]

# Fixing warnings by excluding outliers. this allows the stepwise regression to run properly 
# Keeping models with more than 20 listings
model_counts <- table(cars_data$model)
common_models <- names(model_counts[model_counts > 20])
cars_data$model <- ifelse(cars_data$model %in% common_models, cars_data$model, "Other")

# Keeping colors with more than 20 listings
color_counts <- table(cars_data$color)
common_colors <- names(color_counts[color_counts > 20])
cars_data$color <- ifelse(cars_data$color %in% common_colors, cars_data$color, "Other")

# Keeping states with more than 20 listings
state_counts <- table(cars_data$state)
common_states <- names(state_counts[state_counts > 20])
cars_data$state <- ifelse(cars_data$state %in% common_states, cars_data$state, "Other")

# Converting character columns to factors 
cars_data$model <- as.factor(cars_data$model)
cars_data$title_status <- as.factor(cars_data$title_status)
cars_data$color <- as.factor(cars_data$color)
cars_data$state <- as.factor(cars_data$state)

# Dividing training/test set
set.seed(123)
train.index <- sample(c(1:nrow(cars_data)), nrow(cars_data) * 0.8)
train_data <- cars_data[train.index, ]
test_data  <- cars_data[-train.index, ]

# Setting up 10-fold cross validation
cv_control <- trainControl(method = "cv", number = 10)

# Model 1: Baseline Multiple Linear Regression
set.seed(123)
model_lm <- train(
  price ~ ., 
  data = train_data, 
  method = "lm", 
  trControl = cv_control
)

# Model 2: Backward Stepwise Regression
set.seed(123)
model_step <- train(
  price ~ ., 
  data = train_data, 
  method = "leapBackward", 
  trControl = cv_control
)

# Model 3: Random Forest
set.seed(123)
model_rf <- train(
  price ~ ., 
  data = train_data, 
  method = "rf", 
  ntree = 100,
  trControl = cv_control
)

# Printing 10-fold CV results
print(model_lm)
print(model_step)
print(model_rf)

# Model evaluation
pred_lm <- predict(model_lm, test_data)
pred_step <- predict(model_step, test_data)
pred_rf <- predict(model_rf, test_data)

# Calculating performance metrics
print("Linear Regression Accuracy:")
accuracy(pred_lm, test_data$price)

print("Stepwise Regression Accuracy:")
accuracy(pred_step, test_data$price)

print("Random Forest Accuracy:")
accuracy(pred_rf, test_data$price)

# Calculating R-squared
postResample(pred = pred_lm, obs = test_data$price)
postResample(pred = pred_step, obs = test_data$price)
postResample(pred = pred_rf, obs = test_data$price)