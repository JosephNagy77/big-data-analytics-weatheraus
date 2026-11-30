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

# Season from the date. Summer is Dec-Feb in Australia.
month <- as.numeric(substr(weather$Date, 6, 7))
weather$Season <- ifelse(month %in% c(12, 1, 2), "Summer",
                   ifelse(month %in% c(3, 4, 5), "Autumn",
                   ifelse(month %in% c(6, 7, 8), "Winter", "Spring")))

# Most common value in a column
mode_value <- function(x) {
  x <- x[!is.na(x)]
  if (length(x) == 0) {
    return(NA)
  }
  names(sort(table(x), decreasing = TRUE))[1]
}

# Fill each season on its own.
# A missing summer temperature gets the summer mean, not the winter mean.
# A missing text value gets the most common value in that same season.
for (s in unique(weather$Season)) {
  rows <- weather$Season == s
  for (col in names(weather)) {
    if (col %in% c("Date", "Season")) {
      next
    }
    missing <- rows & is.na(weather[[col]])
    if (is.numeric(weather[[col]])) {
      fill <- mean(weather[[col]][rows], na.rm = TRUE)
      if (is.nan(fill)) {
        fill <- mean(weather[[col]], na.rm = TRUE)
      }
    } else {
      fill <- mode_value(weather[[col]][rows])
      if (is.na(fill)) {
        fill <- mode_value(weather[[col]])
      }
    }
    weather[[col]][missing] <- fill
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
tapply(weather$MaxTemp, weather$Season, mean)
season_test <- aov(MaxTemp ~ Season, data = weather)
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
boxplot(MaxTemp ~ Season, data = weather,
        main = "Maximum temperature by season",
        xlab = "Season",
        ylab = "Maximum temperature (C)")

# ---------------------------------------------------------------------------
# 5. Prepare the data for modelling
#    Training set and test (learning) set.
# ---------------------------------------------------------------------------

# Test set: the same number of real Yes and No days.
# Only 20% of the rainy days are used for testing, so most rainy days stay for training.
set.seed(1)
yes_rows <- which(weather$RainTomorrow == "Yes")
no_rows <- which(weather$RainTomorrow == "No")
n_test_each <- floor(0.2 * length(yes_rows))
test_rows <- c(sample(yes_rows, n_test_each), sample(no_rows, n_test_each))

test_set <- weather[test_rows, ]
train_set <- weather[-test_rows, ]

# SMOTE is used only on the training rainy days. The test set is left as real rows.
# A new rainy row is not a copy. It sits on the line between a rainy day
# and one of the 5 rainy days closest to it.
rain_train <- train_set[train_set$RainTomorrow == "Yes", ]
n_extra <- sum(train_set$RainTomorrow == "No") - nrow(rain_train)
num_cols <- names(train_set)[sapply(train_set, is.numeric)]

x <- as.matrix(rain_train[, num_cols])
sds <- apply(x, 2, sd)
sds[sds == 0] <- 1
xs <- scale(x, center = TRUE, scale = sds)

k <- 5
n <- nrow(xs)
neighbors <- matrix(0L, nrow = n, ncol = k)
b2 <- rowSums(xs^2)
for (start in seq(1, n, by = 400)) {
  idx <- start:min(start + 399, n)
  a <- xs[idx, , drop = FALSE]
  d <- outer(rowSums(a^2), b2, "+") - 2 * (a %*% t(xs))
  d[cbind(seq_along(idx), idx)] <- Inf
  neighbors[idx, ] <- t(apply(d, 1, function(row) order(row)[1:k]))
}

base_i <- sample.int(n, n_extra, replace = TRUE)
nb_i <- neighbors[cbind(base_i, sample.int(k, n_extra, replace = TRUE))]
gap <- runif(n_extra)
new_x <- x[base_i, , drop = FALSE] + gap * (x[nb_i, , drop = FALSE] - x[base_i, , drop = FALSE])

extra <- rain_train[base_i, ]
extra[, num_cols] <- new_x
train_set <- rbind(train_set, extra)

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
cat("The test set has an equal number of real rainy and dry days.\n")
cat("SMOTE added new rainy training rows between each rainy day and a nearby rainy day.\n")
cat("Test accuracy is", round(accuracy * 100, 1), "%.\n")
cat("The model caught", TP, "real rain days (TP) and missed", FN, "(FN).\n")
cat("It also called rain on", FP, "dry days (FP).\n")
