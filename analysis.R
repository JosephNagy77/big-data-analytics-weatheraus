# Big Data Analytics Project
# Dataset: weatherAUS

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------

data_path <- "weatherAUS.csv"

weather <- read.csv(data_path, na.strings = "NA", stringsAsFactors = FALSE)

# ---------------------------------------------------------------------------
# 1. Understand the dataset
#    Describe the variables and state the project objectives here.
# ---------------------------------------------------------------------------

dim(weather)
str(weather)
summary(weather)
head(weather)

# ---------------------------------------------------------------------------
# 2. Data preprocessing and cleaning
# ---------------------------------------------------------------------------

# RainTomorrow is the target, so drop rows where it is missing
weather <- weather[!is.na(weather$RainTomorrow), ]

# Most common value in a column
mode_value <- function(x) {
  x <- x[!is.na(x)]
  names(sort(table(x), decreasing = TRUE))[1]
}

# Numbers: replace NA with the mean. Text columns: replace NA with the mode.
for (col in names(weather)) {
  if (is.numeric(weather[[col]])) {
    weather[[col]][is.na(weather[[col]])] <- mean(weather[[col]], na.rm = TRUE)
  } else {
    weather[[col]][is.na(weather[[col]])] <- mode_value(weather[[col]])
  }
}

# ---------------------------------------------------------------------------
# 3. Hypothesis testing
#    At least one test, with the result and your interpretation.
# ---------------------------------------------------------------------------

# Is afternoon humidity different when it rains the next day?
# H0: mean Humidity3pm is the same for RainTomorrow Yes and No
# If p-value < 0.05, reject H0 (Welch t-test from the lecture)
humid_yes <- weather$Humidity3pm[weather$RainTomorrow == "Yes"]
humid_no <- weather$Humidity3pm[weather$RainTomorrow == "No"]
mean(humid_yes)
mean(humid_no)
t.test(humid_yes, humid_no, var.equal = FALSE)

# Is the maximum temperature different across the four seasons?
# H0: mean MaxTemp is the same in Summer, Autumn, Winter, and Spring
# ANOVA is used because there are more than two groups
month <- as.numeric(substr(weather$Date, 6, 7))
season <- ifelse(month %in% c(12, 1, 2), "Summer",
          ifelse(month %in% c(3, 4, 5), "Autumn",
          ifelse(month %in% c(6, 7, 8), "Winter", "Spring")))
tapply(weather$MaxTemp, season, mean)
season_test <- aov(weather$MaxTemp ~ season)
summary(season_test)
TukeyHSD(season_test)

# ---------------------------------------------------------------------------
# 4. Exploratory data analysis
#    Charts, plus a short comment under each plot.
# ---------------------------------------------------------------------------

# Most days are dry. "No" is much more common than "Yes".
barplot(table(weather$RainTomorrow),
        main = "Rain tomorrow",
        ylab = "Number of days")

# Days before rain have higher afternoon humidity.
# This matches the t-test in section 3.
boxplot(Humidity3pm ~ RainTomorrow, data = weather,
        main = "Afternoon humidity by rain tomorrow",
        xlab = "Rain tomorrow",
        ylab = "Humidity at 3pm (%)")

# Summer is the warmest season and winter is the coolest.
# Autumn and spring look almost the same, as in the Tukey test.
boxplot(weather$MaxTemp ~ season,
        main = "Maximum temperature by season",
        xlab = "Season",
        ylab = "Maximum temperature (C)")

# ---------------------------------------------------------------------------
# 5. Prepare the data for modelling
#    Training set and test (learning) set.
# ---------------------------------------------------------------------------

# 70% of the rows for training, the rest for testing
set.seed(1)
train_rows <- sample(1:nrow(weather), size = floor(0.7 * nrow(weather)))
train_set <- weather[train_rows, ]
test_set <- weather[-train_rows, ]

nrow(train_set)
nrow(test_set)
table(train_set$RainTomorrow)
table(test_set$RainTomorrow)

# ---------------------------------------------------------------------------
# 6. Analytics technique
#    Logistic regression, because RainTomorrow is Yes or No.
# ---------------------------------------------------------------------------

# glm needs the target as 1 (Yes) and 0 (No)
train_set$Rain <- ifelse(train_set$RainTomorrow == "Yes", 1, 0)
test_set$Rain <- ifelse(test_set$RainTomorrow == "Yes", 1, 0)

# Date, location, and wind direction are left out to keep the model simple.
model <- glm(
  Rain ~ MinTemp + MaxTemp + Rainfall + Evaporation + Sunshine +
    WindGustSpeed + WindSpeed9am + WindSpeed3pm +
    Humidity9am + Humidity3pm + Pressure9am + Pressure3pm +
    Cloud9am + Cloud3pm + Temp9am + Temp3pm + RainToday,
  data = train_set,
  family = binomial
)

summary(model)

# Probability of rain tomorrow. 0.5 and above is predicted as Yes.
prob <- predict(model, newdata = test_set, type = "response")
pred <- ifelse(prob >= 0.5, "Yes", "No")

# Confusion matrix: rows are the prediction, columns are the real answer
confusion <- table(Predicted = pred, Actual = test_set$RainTomorrow)
confusion

TP <- confusion["Yes", "Yes"]
FP <- confusion["Yes", "No"]
TN <- confusion["No", "No"]
FN <- confusion["No", "Yes"]

cat("\nTrue positive  (TP):", TP, "\n")
cat("False positive (FP):", FP, "\n")
cat("True negative  (TN):", TN, "\n")
cat("False negative (FN):", FN, "\n")

accuracy <- (TP + TN) / sum(confusion)
cat("\nAccuracy:", accuracy, "\n")

# ---------------------------------------------------------------------------
# 7. Findings
# ---------------------------------------------------------------------------

cat("\nFindings\n")
cat("Afternoon humidity is higher before a rainy day, and maximum temperature follows the seasons.\n")
cat("Logistic regression was trained on 70% of the rows and tested on the rest.\n")
cat("Test accuracy is", round(accuracy * 100, 1), "%.\n")
cat("The model caught", TP, "real rain days (TP) and missed", FN, "(FN).\n")
cat("It also called rain on", FP, "dry days (FP).\n")
cat("About 78% of days are dry, so accuracy stays high even when some rain days are missed.\n")
