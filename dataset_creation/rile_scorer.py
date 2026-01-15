import pandas as pd
import math


class RileScorer:

    rile_cats = {
        "left": [
            "103",
            "105",
            "106",
            "107",
            "202",
            "403",
            "404",
            "406",
            "412",
            "413",
            "504",
            "506",
            "701",
        ],
        "right": [
            "104",
            "201",
            "203",
            "305",
            "401",
            "402",
            "407",
            "414",
            "505",
            "601",
            "603",
            "605",
            "606",
        ],
    }

    @staticmethod
    def get_rile_scoring(labels):
        """
        Input: Csv file from a manifesto downloaded from the Manifesto Project dataset where each row refers to an annotated quasi-sentence.
        Output: Rile score
        """

        le = len(
            [
                l
                for l in labels
                if any(x.startswith(l) for x in RileScorer.rile_cats["left"])
            ]
        ) / len(labels)
        ri = len(
            [
                l
                for l in labels
                if any(x.startswith(l) for x in RileScorer.rile_cats["right"])
            ]
        ) / len(labels)

        return ri - le

    @staticmethod
    def get_left_right_cat(rile_score):
        if rile_score <= -0.2:
            return "left"
        elif rile_score >= 0.2:
            return "right"
        else:
            return "center"

    @staticmethod
    def add_rile_scores(df, group_vars=None):
        if group_vars:
            df["rile_score"] = df.groupby(group_vars)["code"].transform(
                RileScorer.get_rile_scoring
            )
        else:
            df["rile_score"] = df["code"].apply(
                lambda x: RileScorer.get_rile_scoring(labels=[x])
            )
        df["rile_cat"] = df["rile_score"].apply(RileScorer.get_left_right_cat)
        return df
