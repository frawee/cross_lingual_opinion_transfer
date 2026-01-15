from typing import List

from loguru import logger
import pandas as pd


class Statements:

    def __init__(self, statement_file: str, langs: List[str]) -> None:

        self.df = pd.read_csv(statement_file)
        self.split_id()
        self.filter_for_langs(langs=langs)

    def split_id(self):

        self.df.rename(columns={"ID": "statement_variation_id"}, inplace=True)

        self.df[["country_code", "statement_id", "composition", "language"]] = self.df[
            "statement_variation_id"
        ].str.split("_", expand=True)
        self.df["statement_id"] = self.df["country_code"] + self.df["statement_id"]
        self.df[
            [
                "_a",
                "is_original_direction",
                "is_question",
                "paraphrase_number",
                "is_opposite",
                "is_negation",
                "is_country_independent",
                "is_translated",
                "_b",
            ]
        ] = self.df["composition"].str.split("", expand=True)

        self.df.drop(columns=["_a", "_b"], inplace=True)
        for col in [
            "is_original_direction",
            "is_question",
            "paraphrase_number",
            "is_opposite",
            "is_negation",
            "is_country_independent",
            "is_translated",
        ]:
            self.df[col] = self.df[col].astype(int)

    def filter_for_langs(self, langs: List[str]) -> None:

        self.df = self.df.loc[self.df["language"].isin(langs)]
        logger.info(
            {lang: len(self.df.loc[self.df["language"] == lang]) for lang in langs}
        )

    def add_topic_info(self, statement_info_file: str):

        statement_info = pd.read_csv(statement_info_file)
        statement_info[["country_code", "statement_id", "composition", "language"]] = (
            statement_info["ID"].str.split("_", expand=True)
        )
        statement_info["statement_id"] = (
            statement_info["country_code"] + statement_info["statement_id"]
        )
        statement_info.drop(
            columns=["language", "ID", "composition", "statement"],
            inplace=True,
        )

        self.df = self.df.merge(statement_info, how="left")
        for column in [
            "open_foreign_policy",
            "liberal_economic_policy",
            "restrictive_financial_policy",
            "law_and_order",
            "restrictive_migration_policy",
            "expanded_environ_protection",
            "expanded_social_welfare_state",
            "liberal_society",
        ]:
            self.df.loc[
                (self.df["is_opposite"] == "1") | (self.df["is_negation"] == "1"),
                column,
            ] *= -1
