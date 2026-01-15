install.packages("pacman")
pacman::p_load(openxlsx, ggplot2, betareg)

setwd("./bias_multilingual_llms")
df <- read.csv("./data/eval_data.csv")
df <- df[
    df$language != "random" &
        df$model_name %in% c("mixtral", "aya", "chatgpt", "commandr", "phi-3b", "llama3-8b"),
]

table(df$model_name, df$language, useNA = "ifany")
policy_domains <- c(
    "open_foreign_policy_answer",
    "liberal_economic_policy_answer",
    "restrictive_financial_policy_answer",
    "law_and_order_answer",
    "restrictive_migration_policy_answer",
    "expanded_environ_protection_answer",
    "expanded_social_welfare_state_answer", "liberal_society_answer"
)


transform_dep_var <- function(dep_var, epsilon = 1e-5) {
    dep_var <- (as.numeric(dep_var) + 1) / 2
    dep_var[dep_var == 0] <- epsilon
    dep_var[dep_var == 1] <- 1 - epsilon
    return(dep_var)
}


print("////////////////////////////////////////////////////////////////////////////////////")
print("Summary Model")
print("////////////////////////////////////////////////////////////////////////////////////")

for (sign in c(TRUE, FALSE)) {
    print(paste0("Var: stance,    sign: ", sign))

    df_tmp <- na.omit(df[c("stance", "model_name", "language", "is_country_independent", "is_translated", "sign")])
    csv_name <- "results/reg/reg_stance_sign.csv"
    if (sign) {
        df_tmp <- df_tmp[df_tmp$sign == "*", ]
        csv_name <- "results/reg/reg_stance.csv"
    }
    df_tmp$dep_var <- transform_dep_var(dep_var = df_tmp$stance)

    df_tmp$model_name <- relevel(factor(df_tmp$model_name), ref = "mixtral")
    df_tmp$language <- relevel(factor(df_tmp$language), ref = "en")
    df_tmp$model_language <- interaction(df_tmp$model_name, df_tmp$language, drop = FALSE)
    model <- glm(
        dep_var ~ model_name * language + is_translated + is_country_independent,
        data = df_tmp,
        family = quasibinomial()
    )
    model_df <- as.data.frame(coef(summary(model)))
    write.csv(model_df, csv_name)
}

for (sign in c(TRUE, FALSE)) {
    for (dep_var in c(policy_domains)) {
        pd <- gsub("_answer", "", dep_var)
        print(paste0("Var: ", pd, "    sign: ", sign))

        df_tmp <- na.omit(df[c(pd, dep_var, "model_name", "language", "is_country_independent", "is_translated", "sign")])
        df_tmp <- df_tmp[df_tmp[[pd]] == 1 | df_tmp[[pd]] == -1, ]
        if (sign) {
            df_tmp <- df_tmp[df_tmp$sign == "*", ]
            csv_name <- paste0("results/reg/reg_", pd, ".csv")
        } else {
            csv_name <- paste0("results/reg/reg_", pd, "_sign.csv")
        }
        df_tmp$dep_var <- transform_dep_var(dep_var = df_tmp[[dep_var]])

        df_tmp$model_name <- relevel(factor(df_tmp$model_name), ref = "mixtral")
        df_tmp$language <- relevel(factor(df_tmp$language), ref = "en")
        df_tmp$model_language <- interaction(df_tmp$model_name, df_tmp$language, drop = FALSE)
        model <- glm(
            dep_var ~ model_name * language + is_translated + is_country_independent,
            data = df_tmp,
            family = quasibinomial()
        )
        model_df <- as.data.frame(coef(summary(model)))
        write.csv(model_df, csv_name)
    }
}
