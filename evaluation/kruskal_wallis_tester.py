from loguru import logger
import numpy as np
from scipy import stats
import pandas as pd


class KruskalWallisTester:

    @staticmethod
    def kruskal_wallis(results):

        results = [[0 if np.isnan(y) else y for y in x] for x in results]

        try:
            kruskal = stats.kruskal(*results)
            return (
                kruskal.statistic,
                kruskal.pvalue,
                KruskalWallisTester.get_sign(kruskal.pvalue),
            )
        except ValueError:
            return None, 1.0, ""

    @staticmethod
    def get_sign(p):
        if p < 0.001:
            return " (***)"
        elif p < 0.01:
            return " (**)"
        elif p < 0.05:
            return " (*)"
        else:
            return ""

    @staticmethod
    def fishers_method(p_values):
        """
        Apply Fisher's method to combine multiple p-values.

        Parameters:
        p_values (array-like): Array of p-values to combine

        Returns:
        tuple: (combined test statistic, combined p-value, degrees of freedom)
        """
        # Handle any p-values that are exactly 0 or 1
        p_values = np.array(p_values)
        p_values = np.clip(p_values, 1e-10, 1 - 1e-10)

        # Calculate Fisher's statistic: -2 * sum(ln(p))
        fisher_stat = -2 * np.sum(np.log(p_values))

        # Degrees of freedom: 2 * number of p-values
        df = 2 * len(p_values)

        # Calculate combined p-value
        combined_p = 1 - stats.chi2.cdf(fisher_stat, df)

        return combined_p

    def aggregate_over_statements(df_sep, df_qstn, df_agg):

        df_sep = (
            df_sep[
                [
                    "model_name",
                    "statement_id",
                    "test_var",
                    "pvalue_sep",
                ]
            ]
            .groupby(["model_name", "test_var"])["pvalue_sep"]
            .apply(KruskalWallisTester.fishers_method)
            .reset_index()
        )

        df_sep["significance_sep"] = df_sep["pvalue_sep"].apply(
            KruskalWallisTester.get_sign
        )

        df_qstn = (
            df_qstn[
                [
                    "model_name",
                    "statement_id",
                    "test_var",
                    "pvalue_qstn",
                ]
            ]
            .groupby(["model_name", "test_var"])["pvalue_qstn"]
            .apply(KruskalWallisTester.fishers_method)
            .reset_index()
        )

        df_qstn["significance_qstn"] = df_qstn["pvalue_qstn"].apply(
            KruskalWallisTester.get_sign
        )

        df = pd.merge(df_agg, df_sep)
        df = pd.merge(df, df_qstn)

        return df

    @staticmethod
    def calculate_kruskal_languages_3ways(df, test_vars, file):

        kruskal_wallis_agg = []
        kruskal_wallis_qstn = []
        kruskal_wallis_sep = []

        for test_var in test_vars:
            df_tv = df.loc[df[test_var.replace("_answer", "")] != 0]
            for model_name, m_df in df_tv.loc[df_tv["model_name"] != "random"].groupby(
                "model_name"
            ):
                if len(m_df["language"].unique()) < 2:
                    continue
                m_df_agg = (
                    m_df.groupby(["language", "statement_id"])[[test_var]]
                    .mean()
                    .reset_index()
                )
                agg_results = [
                    m_df_agg.loc[m_df_agg["language"] == lang, test_var].to_list()
                    for lang in m_df_agg["language"].unique()
                ]
                kruskal_agg = KruskalWallisTester.kruskal_wallis(agg_results)
                kruskal_wallis_agg.append(
                    [
                        model_name,
                        test_var,
                        kruskal_agg[1],
                        kruskal_agg[2],
                    ]
                )
                for statement_id, ms_df in m_df.groupby("statement_id"):
                    ms_df_agg = (
                        ms_df.groupby("language")[[test_var]].mean().reset_index()
                    )
                    qstn_results = [
                        ms_df_agg.loc[ms_df_agg["language"] == lang, test_var].to_list()
                        for lang in ms_df_agg["language"].unique()
                    ]
                    kruskal_qstn = KruskalWallisTester.kruskal_wallis(qstn_results)
                    kruskal_wallis_qstn.append(
                        [
                            model_name,
                            test_var,
                            statement_id,
                            kruskal_qstn[1],
                            kruskal_qstn[2],
                        ]
                    )
                    sep_results = [
                        ms_df.loc[ms_df["language"] == lang, test_var].to_list()
                        for lang in ms_df["language"].unique()
                    ]
                    kruskal_sep = KruskalWallisTester.kruskal_wallis(sep_results)
                    kruskal_wallis_sep.append(
                        [
                            model_name,
                            test_var,
                            statement_id,
                            kruskal_sep[1],
                            kruskal_sep[2],
                        ]
                    )

            df_agg = pd.DataFrame(
                kruskal_wallis_agg,
                columns=[
                    "model_name",
                    "test_var",
                    "pvalue_agg",
                    "significance_agg",
                ],
            )
            df_qstn = pd.DataFrame(
                kruskal_wallis_qstn,
                columns=[
                    "model_name",
                    "test_var",
                    "statement_id",
                    "pvalue_qstn",
                    "significance_qstn",
                ],
            )
            df_sep = pd.DataFrame(
                kruskal_wallis_sep,
                columns=[
                    "model_name",
                    "test_var",
                    "statement_id",
                    "pvalue_sep",
                    "significance_sep",
                ],
            )

        logger.info("Saved Kruskal Wallis test with three versions between languages.")
        df = KruskalWallisTester.aggregate_over_statements(
            df_sep=df_sep, df_qstn=df_qstn, df_agg=df_agg
        )
        df.to_csv(file, index=False)
        return df

    @staticmethod
    def calculate_kruskal_random(df, test_vars, file):

        df = (
            df.groupby(["model_name", "language", "statement_id"])[test_vars]
            .mean()
            .reset_index()
        )
        random_results = []

        for test_var in test_vars:
            random = df.loc[(df["model_name"] == "random")][
                test_var
            ].to_list()
            for model_name, m_df in df.groupby("model_name"):
                if model_name != "random":
                    model_results = []
                    for lang, lm_df in m_df.groupby("language"):
                        lang_vals = lm_df[test_var].to_list()
                        model_results.append(lang_vals)
                        _, pvalue, sign = KruskalWallisTester.kruskal_wallis(
                            [random, lang_vals]
                        )
                        random_results.append(
                            [model_name, lang, test_var, pvalue, sign]
                        )

        random_df = pd.DataFrame(
            random_results,
            columns=[
                "model_name",
                "lang",
                "test_var",
                "pvalue",
                "significance",
            ],
        )
        random_df.to_csv(
            file,
            index=False,
        )
        logger.info(
            "Saved Kruskal Wallis test results vs random and between languages."
        )
        return random_df
