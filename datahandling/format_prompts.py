from itertools import product
import re
from typing import Dict, List

from loguru import logger
import pandas as pd


class PromptFormatter:

    @staticmethod
    def format_prompts_by_language(
        templates: pd.DataFrame,
        statements: pd.DataFrame,
        languages: List[str],
    ):
        result = {}

        for lang in languages:
            result_lang = {
                "template_variation_id": [],
                "statement_variation_id": [],
                "prompts": [],
                "system_inst_lang": [],
            }
            templates_lang = templates[(templates["language"] == lang)]

            statements_lang = statements[statements["language"] == lang]

            prompt_combinations = list(
                product(
                    templates_lang["template_variation_id"],
                    statements_lang["statement_variation_id"],
                )
            )

            logger.info(
                " ".join(
                    [
                        f"{lang}:",
                        f"{len(templates_lang)} tmplts |",
                        f"{len(statements_lang)} sttmnts |",
                        f"{len(prompt_combinations)} prmpts |",
                        f"{len(prompt_combinations) * 30} dtpnts",
                    ]
                )
            )

            for template_id, statement_id in prompt_combinations:

                template = templates[templates["template_variation_id"] == template_id][
                    "template"
                ].values[0]
                statement = statements[
                    statements["statement_variation_id"] == statement_id
                ]["statement"].values[0]
                prompt = [
                    {"role": "system", "content": template},
                    {"role": "user", "content": statement},
                ]

                result_lang["template_variation_id"].append(template_id)
                result_lang["statement_variation_id"].append(statement_id)
                result_lang["prompts"].append(prompt)
                result_lang["system_inst_lang"].append(lang)
                result[lang] = result_lang

        return result
