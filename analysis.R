# Big Data Analytics Project
# Dataset: weatherAUS (daily weather observations, Australia)
#
# Open this folder as an RStudio project (Big-Data-Analytics.Rproj),
# then write your analysis in the sections below.

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------

data_path <- "weatherAUS.csv"

weather <- read.csv(
  data_path,
  na.strings = "NA",
  stringsAsFactors = FALSE
)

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



# ---------------------------------------------------------------------------
# 3. Hypothesis testing
#    At least one test, with the result and your interpretation.
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# 4. Exploratory data analysis
#    Charts, plus a short comment under each plot.
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# 5. Prepare the data for modelling
#    Training set and test (learning) set.
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# 6. Analytics technique
#    Example options from the course: regression, ID3, Apriori, k-means.
#    Justify the choice, then report the performance measures.
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# 7. Findings
# ---------------------------------------------------------------------------


