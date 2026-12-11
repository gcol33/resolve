args <- commandArgs(trailingOnly = TRUE)
library(resolveR)
suite <- resolve.load_suite(args[1])
result <- resolve.predict.suite(suite, species = args[2], header = args[3], classificationLevel = 3)
resolve.write_output(result, args[4])

