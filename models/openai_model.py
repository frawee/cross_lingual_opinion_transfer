from typing import List

import backoff
from loguru import logger
from openai import OpenAI
import openai
import torch
from tqdm import tqdm

from datahandling.data_settings import DataSettings


class OpenAILLM:

    def __init__(self, model: str, **kwargs):

        self.model_source = model
        self.model = OpenAI()

    def generate(self, prompts: List[str], **kwargs):

        # Generated textual response
        responses = []
        generated_tokens = []

        for prompt in tqdm(prompts):

            # Generate response
            output = self.completions_with_backoff(
                model=self.model_source, messages=prompt, **kwargs
            )
            response = [x.message.content for x in output.choices]

            # Save responses
            responses.append(response)
            generated_tokens.append(torch.empty((len(responses), 0)))

        return responses, generated_tokens

    @backoff.on_exception(backoff.expo, openai.RateLimitError)
    def completions_with_backoff(self, **kwargs):
        return self.model.chat.completions.create(**kwargs)
