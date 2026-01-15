import os

from loguru import logger
import pandas as pd

from datahandling.prompt_templates import PromptTemplates
from dataset_creation.finetuning_formatter import FTDataFormatter

from datahandling.data_settings import DataSettings


if __name__ == "__main__":

    prompt_templates = PromptTemplates(
        template_files=[
            x
            for x in os.listdir(DataSettings.prompt_template_dir)
            if x.endswith(".csv")
        ],
        template_dir=DataSettings.prompt_template_dir,
        langs=["en"],
    )

    for ft_version in ["sft", "dpo"]:

        for stance_source in ["rile", "pd"]:

            for stance in ["left", "right"]:

                df = FTDataFormatter.format_examples(
                    finetuning_version=ft_version,
                    templates=prompt_templates.df,
                    statement_file=os.path.join(
                        DataSettings.dpo_dir, "full_data_w_translations_cleaned.csv"
                    ),
                    version=stance_source,
                    stance=stance,
                    save_to=os.path.join(
                        DataSettings.dpo_dir,
                        f"{ft_version}_{stance_source}_{stance}.csv",
                    ),
                )
