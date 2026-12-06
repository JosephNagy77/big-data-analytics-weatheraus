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

# These groups stay fixed so train and test use the same category labels.
weather$Location <- as.factor(weather$Location)
weather$WindGustDir <- as.factor(weather$WindGustDir)
weather$WindDir9am <- as.factor(weather$WindDir9am)
weather$WindDir3pm <- as.factor(weather$WindDir3pm)
weather$Season <- as.factor(weather$Season)
weather$RainToday <- as.factor(weather$RainToday)

# Test set: the same number of real Yes and No days.
# This split ignores the date. Section 8 tests the same idea in time order.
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

# Location, wind direction, and season are added to the previous model.
model <- glm(
  Rain ~ MinTemp + MaxTemp + Rainfall + Evaporation + Sunshine +
    WindGustSpeed + WindSpeed9am + WindSpeed3pm +
    Humidity9am + Humidity3pm + Pressure9am + Pressure3pm +
    Cloud9am + Cloud3pm + Temp9am + Temp3pm + RainToday +
    Location + WindGustDir + WindDir9am + WindDir3pm + Season,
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
recall <- TP / (TP + FN)
precision <- TP / (TP + FP)
cat("\nAccuracy:", accuracy, "\n")
cat("Rain recall:", recall, "\n")
cat("Rain precision:", precision, "\n")

# Decision tree on the same training rows and the same test rows.
# The lab uses ctree from the party package. That package is not available here,
# so this uses rpart, R's decision tree.
library(rpart)
tree_model <- rpart(
  RainTomorrow ~ MinTemp + MaxTemp + Rainfall + Evaporation + Sunshine +
    WindGustSpeed + WindSpeed9am + WindSpeed3pm +
    Humidity9am + Humidity3pm + Pressure9am + Pressure3pm +
    Cloud9am + Cloud3pm + Temp9am + Temp3pm + RainToday,
  data = train_set,
  method = "class"
)
print(tree_model)
plot(tree_model)
text(tree_model, pretty = 0)

tree_pred <- predict(tree_model, newdata = test_set, type = "class")
tree_confusion <- table(Predicted = tree_pred, Actual = test_set$RainTomorrow)
tree_confusion

tree_TP <- tree_confusion["Yes", "Yes"]
tree_FP <- tree_confusion["Yes", "No"]
tree_TN <- tree_confusion["No", "No"]
tree_FN <- tree_confusion["No", "Yes"]
tree_accuracy <- (tree_TP + tree_TN) / sum(tree_confusion)
tree_recall <- tree_TP / (tree_TP + tree_FN)
tree_precision <- tree_TP / (tree_TP + tree_FP)

cat("\nDecision tree\n")
cat("True positive  (TP):", tree_TP, "\n")
cat("False positive (FP):", tree_FP, "\n")
cat("True negative  (TN):", tree_TN, "\n")
cat("False negative (FN):", tree_FN, "\n")
cat("Accuracy:", tree_accuracy, "\n")
cat("Rain recall:", tree_recall, "\n")
cat("Rain precision:", tree_precision, "\n")

cat("\nComparison on the same balanced test\n")
cat("Previous logistic regression: accuracy 78.2%, recall 76.9%, precision 78.9%\n")
cat("With location, wind direction, and season: accuracy", round(accuracy * 100, 1),
    "%, recall", round(recall * 100, 1),
    "%, precision", round(precision * 100, 1), "%\n")
cat("Decision tree:       accuracy", round(tree_accuracy * 100, 1),
    "%, recall", round(tree_recall * 100, 1),
    "%, precision", round(tree_precision * 100, 1), "%\n")

# ---------------------------------------------------------------------------
# 7. Findings
# ---------------------------------------------------------------------------

cat("\nFindings\n")
cat("Afternoon humidity is higher before a rainy day, and maximum temperature follows the seasons.\n")
cat("The test set has an equal number of real rainy and dry days.\n")
cat("SMOTE added new rainy training rows between each rainy day and a nearby rainy day.\n")
cat("Adding location, wind direction, and season changes logistic accuracy from 78.2% to",
    round(accuracy * 100, 1), "%.\n")
cat("Rain recall goes from 76.9% to", round(recall * 100, 1),
    "%, and precision goes from 78.9% to", round(precision * 100, 1), "%.\n")
cat("The decision tree accuracy is", round(tree_accuracy * 100, 1),
    "% and it catches", round(tree_recall * 100, 1), "% of rain days.\n")

# ---------------------------------------------------------------------------
# 8. Time series
#    Each location is a daily sequence. Training must use earlier days only.
# ---------------------------------------------------------------------------

weather$Rain01 <- ifelse(weather$RainTomorrow == "Yes", 1, 0)
weather$YearMonth <- substr(weather$Date, 1, 7)

monthly_rain <- tapply(weather$Rain01, weather$YearMonth, mean)
monthly_temp <- tapply(weather$MaxTemp, weather$YearMonth, mean)
monthly_hum <- tapply(weather$Humidity3pm, weather$YearMonth, mean)

start_year <- as.numeric(substr(names(monthly_rain)[1], 1, 4))
start_month <- as.numeric(substr(names(monthly_rain)[1], 6, 7))
rain_ts <- ts(as.numeric(monthly_rain), frequency = 12, start = c(start_year, start_month))
temp_ts <- ts(as.numeric(monthly_temp), frequency = 12, start = c(start_year, start_month))
hum_ts <- ts(as.numeric(monthly_hum), frequency = 12, start = c(start_year, start_month))

# The same shape comes back every year: wetter months, hotter months, more humid months.
plot(rain_ts, main = "Monthly share of days with rain tomorrow",
     ylab = "Share of days", xlab = "Year")
plot(temp_ts, main = "Monthly mean maximum temperature",
     ylab = "Degrees C", xlab = "Year")
plot(hum_ts, main = "Monthly mean humidity at 3pm",
     ylab = "Humidity (%)", xlab = "Year")

# Lecture split: observed series, long-term trend, yearly season, leftover noise.
rain_parts <- decompose(rain_ts)
plot(rain_parts)
season_effect <- round(rain_parts$season[1:12], 3)
names(season_effect) <- month.abb[((start_month - 1) + 0:11) %% 12 + 1]
cat("Seasonal effect on the monthly rain rate:\n")
for (i in seq_along(season_effect)) {
  cat(names(season_effect)[i], season_effect[i], "\n")
}

# ACF / PACF: lag 12 is the same month one year later.
acf(rain_ts, lag.max = 36, main = "ACF of monthly rain rate")
pacf(rain_ts, lag.max = 36, main = "PACF of monthly rain rate")

# Forecast the last 12 months from the earlier months only.
n_months <- length(rain_ts)
rain_past <- ts(rain_ts[1:(n_months - 12)], frequency = 12, start = start(rain_ts))
month_fit <- arima(rain_past, order = c(1, 0, 1),
                    seasonal = list(order = c(1, 0, 0), period = 12))
month_fc <- predict(month_fit, n.ahead = 12)
plot(rain_ts, main = "Monthly rain rate: actual and ARIMA forecast",
     ylab = "Share of days", xlab = "Year")
lines(month_fc$pred, col = "red", lwd = 2)

# Row-level test: train on days up to a cutoff, score only later days.
# Both models below use this same future. Neither one sees those days while training.
all_dates <- sort(unique(weather$Date))
cutoff <- all_dates[floor(0.8 * length(all_dates))]
past <- weather[weather$Date <= cutoff, ]
future <- weather[weather$Date > cutoff, ]
cat("\nTime-ordered cutoff:", cutoff, "\n")
cat("Future days:", nrow(future), "\n")
table(future$RainTomorrow)

past$Rain <- past$Rain01
future$Rain <- future$Rain01
time_model <- glm(
  Rain ~ MinTemp + MaxTemp + Rainfall + Evaporation + Sunshine +
    WindGustSpeed + WindSpeed9am + WindSpeed3pm +
    Humidity9am + Humidity3pm + Pressure9am + Pressure3pm +
    Cloud9am + Cloud3pm + Temp9am + Temp3pm + RainToday,
  data = past,
  family = binomial
)
time_prob <- predict(time_model, newdata = future, type = "response")
time_pred <- ifelse(time_prob >= 0.5, "Yes", "No")
time_confusion <- table(Predicted = time_pred, Actual = future$RainTomorrow)
time_confusion
time_TP <- time_confusion["Yes", "Yes"]
time_FP <- time_confusion["Yes", "No"]
time_TN <- time_confusion["No", "No"]
time_FN <- time_confusion["No", "Yes"]
time_accuracy <- (time_TP + time_TN) / sum(time_confusion)
time_recall <- time_TP / (time_TP + time_FN)
time_precision <- time_TP / (time_TP + time_FP)

# ARIMA uses only the past sequence of rainy/dry days at that location.
# Each test day is a one-step forecast from the days already seen.
# A forecast of 0.5 or more is called Yes, same rule as logistic regression.
future$arima_pred <- NA
for (loc in unique(future$Location)) {
  hist <- past[past$Location == loc, ]
  hist <- hist[order(hist$Date), ]
  idx <- which(future$Location == loc)
  idx <- idx[order(future$Date[idx])]
  y <- hist$Rain01
  fut_y <- future$Rain01[idx]
  if (length(y) < 30) {
    p <- rep(mean(past$Rain01), length(idx))
  } else {
    fit <- try(arima(y, order = c(1, 0, 1)), silent = TRUE)
    if (inherits(fit, "try-error")) {
      p <- rep(mean(y), length(idx))
    } else {
      mu <- unname(fit$coef["intercept"])
      phi <- unname(fit$coef["ar1"])
      theta <- unname(fit$coef["ma1"])
      y_prev <- tail(y, 1)
      e_prev <- tail(as.numeric(residuals(fit)), 1)
      p <- numeric(length(idx))
      for (i in seq_along(idx)) {
        p[i] <- mu + phi * (y_prev - mu) + theta * e_prev
        e_prev <- fut_y[i] - p[i]
        y_prev <- fut_y[i]
      }
    }
  }
  future$arima_pred[idx] <- ifelse(p >= 0.5, "Yes", "No")
}

arima_confusion <- table(Predicted = future$arima_pred, Actual = future$RainTomorrow)
arima_confusion
arima_TP <- arima_confusion["Yes", "Yes"]
arima_FP <- arima_confusion["Yes", "No"]
arima_TN <- arima_confusion["No", "No"]
arima_FN <- arima_confusion["No", "Yes"]
arima_accuracy <- (arima_TP + arima_TN) / sum(arima_confusion)
arima_recall <- arima_TP / (arima_TP + arima_FN)
arima_precision <- arima_TP / (arima_TP + arima_FP)

cat("\nLogistic regression on later days only\n")
cat("True positive  (TP):", time_TP, "\n")
cat("False positive (FP):", time_FP, "\n")
cat("True negative  (TN):", time_TN, "\n")
cat("False negative (FN):", time_FN, "\n")
cat("Accuracy:", time_accuracy, "\n")
cat("Rain recall:", time_recall, "\n")
cat("Rain precision:", time_precision, "\n")

cat("\nARIMA on later days only\n")
cat("True positive  (TP):", arima_TP, "\n")
cat("False positive (FP):", arima_FP, "\n")
cat("True negative  (TN):", arima_TN, "\n")
cat("False negative (FN):", arima_FN, "\n")
cat("Accuracy:", arima_accuracy, "\n")
cat("Rain recall:", arima_recall, "\n")
cat("Rain precision:", arima_precision, "\n")

cat("\nComparison on days after", cutoff, "\n")
cat("Logistic regression: accuracy", round(time_accuracy * 100, 1),
    "%, recall", round(time_recall * 100, 1),
    "%, precision", round(time_precision * 100, 1), "%\n")
cat("ARIMA:               accuracy", round(arima_accuracy * 100, 1),
    "%, recall", round(arima_recall * 100, 1),
    "%, precision", round(arima_precision * 100, 1), "%\n")
cat("The 78.2% logistic score was on a shuffled test with 6,375 rainy and 6,375 dry days.\n")
cat("This test is the later calendar days, with the real mix of rainy and dry days.\n")
