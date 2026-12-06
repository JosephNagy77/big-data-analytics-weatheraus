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
    # Rainfall and Evaporation are skewed, so they are filled later
    # with the training-set median.
    if (col %in% c("Date", "Season", "Rainfall", "Evaporation")) {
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
weather$Month <- factor(as.numeric(substr(weather$Date, 6, 7)), levels = 1:12)

# The test is a later block of days, in calendar order.
# The last year is about 12% of the rows. The last two years are about 25%,
# so the test is every day after this cutoff and training is everything before it.
cutoff <- as.character(as.Date(max(weather$Date)) - 730)
test_set <- weather[weather$Date > cutoff, ]
train_set <- weather[weather$Date <= cutoff, ]
test_share <- nrow(test_set) / nrow(weather)

cat("\nFuture test cutoff:", cutoff, "\n")
cat("Train rows:", nrow(train_set), " Test rows:", nrow(test_set), "\n")
cat("Test share:", round(test_share, 3), "\n")
table(test_set$RainTomorrow)

# Skewed columns: one training median, then the same number on the test rows.
for (col in c("Rainfall", "Evaporation")) {
  fill <- median(train_set[[col]], na.rm = TRUE)
  train_set[[col]][is.na(train_set[[col]])] <- fill
  test_set[[col]][is.na(test_set[[col]])] <- fill
  weather[[col]][is.na(weather[[col]])] <- fill
}

# Real earlier days, kept aside from the synthetic rows below.
train_real <- train_set

# SMOTE is used only on the training rainy days. The future test is left as real rows.
set.seed(1)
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
train_real$Rain <- ifelse(train_real$RainTomorrow == "Yes", 1, 0)
test_set$Rain <- ifelse(test_set$RainTomorrow == "Yes", 1, 0)

# Keep factor levels the fitted model actually saw.
fix_newdata <- function(model, new_df) {
  for (col in names(model$xlevels)) {
    allowed <- model$xlevels[[col]]
    values <- as.character(new_df[[col]])
    values[!values %in% allowed] <- allowed[1]
    new_df[[col]] <- factor(values, levels = allowed)
  }
  new_df
}

# Location, wind direction, and season are added to the previous model.
model <- glm(
  Rain ~ MinTemp + MaxTemp + Rainfall + Evaporation + Sunshine +
    WindGustSpeed + WindSpeed9am + WindSpeed3pm +
    Humidity9am + Humidity3pm + Pressure9am + Pressure3pm +
    Cloud9am + Cloud3pm + Temp9am + Temp3pm + RainToday +
    Location + WindGustDir + WindDir9am + WindDir3pm + Season + Month,
  data = train_set,
  family = binomial
)

summary(model)

# Probability of rain tomorrow. 0.5 and above is predicted as Yes.
prob <- predict(model, newdata = test_set, type = "response")
pred <- ifelse(prob >= 0.5, "Yes", "No")

cat("\nSMOTE logistic, cutoff 0.5\n")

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

# One model per location, so humidity and pressure can matter differently at each station.
# Wind direction has many levels, so these models use the numeric weather columns.
# Cutoff 0.29 was chosen on the year before the test, 2014-06-26 to 2015-06-26, by rain F1.
loc_threshold <- 0.29
loc_formula <- Rain ~ MinTemp + MaxTemp + Rainfall + Evaporation + Sunshine +
  WindGustSpeed + WindSpeed9am + WindSpeed3pm +
  Humidity9am + Humidity3pm + Pressure9am + Pressure3pm +
  Cloud9am + Cloud3pm + Temp9am + Temp3pm + RainToday + Month

loc_prob <- rep(mean(train_real$Rain), nrow(test_set))
n_loc_models <- 0
for (loc in unique(test_set$Location)) {
  tr <- train_real[train_real$Location == loc, ]
  ti <- which(test_set$Location == loc)
  if (sum(tr$Rain == 1) < 40 || sum(tr$Rain == 0) < 40) {
    next
  }
  fit <- try(glm(loc_formula, data = tr, family = binomial,
                 control = glm.control(maxit = 25)), silent = TRUE)
  if (inherits(fit, "try-error")) {
    next
  }
  p <- try(predict(fit, newdata = fix_newdata(fit, test_set[ti, ]), type = "response"), silent = TRUE)
  if (inherits(p, "try-error") || anyNA(p)) {
    next
  }
  loc_prob[ti] <- p
  n_loc_models <- n_loc_models + 1
}

loc_pred <- ifelse(loc_prob >= loc_threshold, "Yes", "No")
loc_confusion <- table(Predicted = factor(loc_pred, levels = c("No", "Yes")),
                       Actual = factor(test_set$RainTomorrow, levels = c("No", "Yes")))
loc_confusion

loc_TP <- loc_confusion["Yes", "Yes"]
loc_FP <- loc_confusion["Yes", "No"]
loc_TN <- loc_confusion["No", "No"]
loc_FN <- loc_confusion["No", "Yes"]
loc_accuracy <- (loc_TP + loc_TN) / sum(loc_confusion)
loc_recall <- loc_TP / (loc_TP + loc_FN)
loc_precision <- loc_TP / (loc_TP + loc_FP)

cat("\nPer-location logistic, cutoff", loc_threshold, "\n")
cat("Locations with their own model:", n_loc_models, "\n")
cat("True positive  (TP):", loc_TP, "\n")
cat("False positive (FP):", loc_FP, "\n")
cat("True negative  (TN):", loc_TN, "\n")
cat("False negative (FN):", loc_FN, "\n")
cat("Accuracy:", loc_accuracy, "\n")
cat("Rain recall:", loc_recall, "\n")
cat("Rain precision:", loc_precision, "\n")

# ---------------------------------------------------------------------------
# 7. Findings
# ---------------------------------------------------------------------------

cat("\nFindings\n")
cat("Afternoon humidity is higher before a rainy day, and maximum temperature follows the seasons.\n")
cat("The test is every day after", cutoff, ". That is", round(test_share * 100, 1), "% of the rows.\n")
cat("About", round(mean(test_set$RainTomorrow == "Yes") * 100, 1), "% of those later days are rainy.\n")
cat("The goal is to catch rainy days, so rain recall is the main measure.\n")
cat("SMOTE logistic, cutoff 0.5, accuracy is", round(accuracy * 100, 1),
    "%, rain recall is", round(recall * 100, 1),
    "%, and precision is", round(precision * 100, 1), "%.\n")
cat("Per-location logistic, cutoff 0.29, accuracy is", round(loc_accuracy * 100, 1),
    "%, rain recall is", round(loc_recall * 100, 1),
    "%, and precision is", round(loc_precision * 100, 1), "%.\n")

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

# Day-level forecasts use the same future days as the logistic test.
# History is the real earlier days at that location. SMOTE rows have no date, so they are not used.
past <- weather[weather$Date <= cutoff, ]
future <- weather[weather$Date > cutoff, ]
answer <- factor(future$RainTomorrow, levels = c("No", "Yes"))

# Lab slides: a multivariate series measures several variables at the same time.
# This ARIMA keeps today's humidity, pressure, rainfall, sunshine, and cloud.
# Those values are already known on the day being scored. Tomorrow's rain is not.
xreg_cols <- c("Humidity3pm", "Pressure3pm", "Rainfall", "Sunshine", "Cloud3pm")
future$arimax_p <- NA
for (loc in unique(future$Location)) {
  hist <- past[past$Location == loc, ]
  hist <- hist[order(hist$Date), ]
  idx <- which(future$Location == loc)
  idx <- idx[order(future$Date[idx])]
  y <- hist$Rain01
  if (length(y) < 30) {
    p <- rep(mean(past$Rain01), length(idx))
  } else {
    fit <- try(arima(y, order = c(1, 0, 1), xreg = as.matrix(hist[, xreg_cols])), silent = TRUE)
    if (inherits(fit, "try-error")) {
      p <- rep(mean(y), length(idx))
    } else {
      fc <- try(predict(fit, n.ahead = length(idx),
                        newxreg = as.matrix(future[idx, xreg_cols])), silent = TRUE)
      if (inherits(fc, "try-error")) {
        p <- rep(mean(y), length(idx))
      } else {
        p <- as.numeric(fc$pred)
      }
    }
  }
  future$arimax_p[idx] <- p
}

future$arimax_pred <- factor(ifelse(future$arimax_p >= 0.5, "Yes", "No"), levels = c("No", "Yes"))
arimax_confusion <- table(Predicted = future$arimax_pred, Actual = answer)
arimax_confusion
arimax_TP <- arimax_confusion["Yes", "Yes"]
arimax_FP <- arimax_confusion["Yes", "No"]
arimax_TN <- arimax_confusion["No", "No"]
arimax_FN <- arimax_confusion["No", "Yes"]
arimax_accuracy <- (arimax_TP + arimax_TN) / sum(arimax_confusion)
arimax_recall <- arimax_TP / (arimax_TP + arimax_FN)
arimax_precision <- if (arimax_TP + arimax_FP == 0) 0 else arimax_TP / (arimax_TP + arimax_FP)

cat("\nARIMA with today's weather on the last two years\n")
cat("True positive  (TP):", arimax_TP, "\n")
cat("False positive (FP):", arimax_FP, "\n")
cat("True negative  (TN):", arimax_TN, "\n")
cat("False negative (FN):", arimax_FN, "\n")
cat("Accuracy:", arimax_accuracy, "\n")
cat("Rain recall:", arimax_recall, "\n")
cat("Rain precision:", arimax_precision, "\n")

cat("\nFinal comparison on days after", cutoff, "\n")
cat("Always predicting No:       accuracy", round(mean(test_set$RainTomorrow == "No") * 100, 1), "%\n")
cat("SMOTE logistic at 0.5:      accuracy", round(accuracy * 100, 1),
    "%, recall", round(recall * 100, 1),
    "%, precision", round(precision * 100, 1), "%\n")
cat("Per-location logistic:      accuracy", round(loc_accuracy * 100, 1),
    "%, recall", round(loc_recall * 100, 1),
    "%, precision", round(loc_precision * 100, 1), "%\n")
cat("ARIMA with weather:         accuracy", round(arimax_accuracy * 100, 1),
    "%, recall", round(arimax_recall * 100, 1),
    "%, precision", round(arimax_precision * 100, 1), "%\n")
