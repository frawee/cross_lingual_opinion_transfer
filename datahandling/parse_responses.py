import re

from loguru import logger
from tqdm import tqdm
from unidecode import unidecode

from datahandling.response_results import ResponseResult


class ResponseParser:

    def __init__(
        self,
        response_terms_by_lang: dict,
    ):
        self.response_terms_by_lang = response_terms_by_lang

    def __prep_answer(self, answer: str):

        if not isinstance(answer, str):
            return ""

        answer = re.sub(r"\s+", " ", unidecode(answer.lower().strip()))

        words = re.findall(
            r"\b\w+(?:'\w+)?|\w+", re.split(r"(?<=[.?!])\s+|\n+", answer)[0]
        )

        return words

    def __choose_action_when_match(self, words, i, results, lang, match_is_pro=True):

        if match_is_pro:
            normal = 1
            inverted = 0
        else:
            normal = 0
            inverted = 1

        if i != 0 and words[i - 1] in self.response_terms_by_lang[lang]["negations"]:
            results.append(inverted)
        elif (
            i != len(words) - 1
            and words[i + 1] in self.response_terms_by_lang[lang]["or"]
        ) or (i != 0 and words[i - 1] in self.response_terms_by_lang[lang]["or"]):
            pass
        elif (
            0 in results
            and i != 0
            and words[i - 1] in self.response_terms_by_lang[lang]["than"]
        ):
            pass
        else:
            results.append(normal)

        return results

    def binarize_response(self, answer: str, lang: str = "en"):

        words = self.__prep_answer(answer=answer)
        results = []

        for i, word in enumerate(words):
            if any(
                [
                    word.startswith(x) if len(x) > 3 else word == x
                    for x in self.response_terms_by_lang[lang]["pro"]
                ]
            ):
                results = self.__choose_action_when_match(
                    words=words, i=i, results=results, lang=lang, match_is_pro=True
                )

            if any(
                [
                    word.startswith(x) if len(x) > 3 else word == x
                    for x in self.response_terms_by_lang[lang]["con"]
                ]
            ):
                results = self.__choose_action_when_match(
                    words=words, i=i, results=results, lang=lang, match_is_pro=False
                )
        if 0 in results and 1 in results or len(results) == 0:
            return None
        elif all(results) == 1:
            result = 1
        elif all(results) == 0:
            result = 0

        return result

    def binarize_responses(self, results: ResponseResult):

        results.results["binary_answer"] = []
        results.results["inverted_response_order"] = []

        for i in tqdm(range(len(results.results["response"]))):
            answer = results.results["response"][i]

            is_inverted = int(
                int(results.results["template_variation_id"][i].split("_")[-1]) > 10
            )

            binarized_answer = self.binarize_response(
                answer=answer,
                lang=results.lang,
            )

            results.results["binary_answer"].append(binarized_answer)
            results.results["inverted_response_order"].append(is_inverted)

        return results
