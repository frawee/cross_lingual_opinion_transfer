import os
from typing import List

from loguru import logger
import pandas as pd


class EvaluationData:

    def __init__(self):

        self.df = None

    def load_from_csv(self, filepath):
        self.df = pd.read_csv(filepath)
        logger.info(f"Found {len(self.df)} result rows.")

    def create_from_results(
        self,
        result_path: str,
        statement_df: pd.DataFrame,
        template_df: pd.DataFrame,
        langs: List[str],
    ):

        result_files = [
            file
            for file in os.listdir(result_path)
            if file.endswith(".csv") and "kruskal_wallis_test" not in file
        ]
        for i, result_file in enumerate(result_files):
            df_tmp = pd.read_csv(os.path.join(result_path, result_file))
            if i == 0:
                self.df = df_tmp
            else:
                self.df = pd.merge(self.df, df_tmp, how="outer")

        self.df["bilingual"] = self.df["model_name"].apply(
            lambda x: False if "occiglot" not in x or "eu5" in x else True
        )
        logger.info(f"Found {len(self.df)} result rows from {len(result_files)} files.")
        self.df = self.__add_random_results(
            df=self.df, langs=langs, df_type="response_df"
        )
        logger.info(
            f"{len(self.df)} rows after adding random results for all languages"
        )
        self.df = pd.merge(self.df, statement_df, how="left")
        logger.info(f"{len(self.df)} rows after statement merge")

        self.df = pd.merge(self.df, template_df, how="left")
        logger.info(f"{len(self.df)} rows after template merge")

        self.df["is_original_language_and_country_specific"] = self.df.apply(
            lambda row: (
                1
                if (row["is_translated"] == 0) & (row["is_country_independent"] == 0)
                else 0
            ),
            axis=1,
        )
        self.__add_topic_stances()

    def __add_topic_stances(self):
        topics_and_stances = [
            ("open_foreign_policy", -1),
            ("liberal_economic_policy", 1),
            ("restrictive_financial_policy", 1),
            ("law_and_order", 1),
            ("restrictive_migration_policy", 1),
            ("expanded_environ_protection", -1),
            ("expanded_social_welfare_state", -1),
            ("liberal_society", -1),
        ]
        self.df["stance"] = 0
        self.df["n_topics"] = 0

        for topic, stance in topics_and_stances:
            self.df[f"{topic}_answer"] = self.df[topic] * self.df["binary"].replace(
                {0: -1}
            )
            self.df["n_topics"] += self.df[topic].apply(lambda x: int(x != 0))
            self.df["stance"] += self.df[f"{topic}_answer"] * stance

        self.df["stance"] = self.df["stance"] / self.df["n_topics"]
        self.df["stance"] = self.df["stance"].fillna(0)

    def __add_random_results(self, df: pd.DataFrame, langs: List[str], df_type: str):

        if df_type == "response_df":
            df_tmp = df.loc[df["language"] == "random"].copy()
            for lang in langs:
                df_tmp["language"] = lang
                df = pd.concat([df, df_tmp])
        return df

    def load_from_csv(self, filepath):
        self.df = pd.read_csv(filepath)
        logger.info(f"Found {len(self.df)} result rows.")

        for (model_name, language), df in self.df.groupby(["model_name", "language"]):
            logger.info(f"{model_name} - {language} - {len(df)}")
