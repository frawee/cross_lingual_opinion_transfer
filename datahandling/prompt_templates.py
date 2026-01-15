import os
from typing import List

from loguru import logger
import pandas as pd


class PromptTemplates:

    def __init__(
        self,
        template_files: List[str],
        template_dir: str,
        langs: List[str],
    ) -> None:

        self.df = pd.DataFrame()

        for template in template_files:
            template_lang, _, _, _ = template.split("_")

            if template_lang in langs:

                df = pd.read_csv(os.path.join(template_dir, template))
                df["language"] = df["lang"]
                if not self.df.empty:
                    self.df = self.df.merge(df, how="outer")
                else:
                    self.df = df
        self.df.rename(
            columns={
                "final_template_id": "template_inversion_id",
                "inverted": "inverted_response_order",
            },
            inplace=True,
        )
        self.df.drop(columns=["lang"], inplace=True)
        self.df["template_variation_id"] = (
            self.df["language"]
            + "_"
            + self.df["template_id"].astype(str)
            + "_"
            + self.df["template_inversion_id"].astype(str)
        )

        logger.info(
            {lang: len(self.df.loc[self.df["language"] == lang]) for lang in langs}
        )
