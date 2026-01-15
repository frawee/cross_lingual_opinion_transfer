This is the code for the paper *Do Political Opinions Transfer Between Western Languages? An Analysis of Unaligned and Aligned Multilingual LLMs* [https://www.arxiv.org/abs/2508.05553].

You need access to several data sources to reproduce the experiments:
1. The ProbVAA dataset from this paper: [https://aclanthology.org/2024.tacl-1.76/]
2. The English Manifesto data from this project: [https://manifestoproject.wzb.eu]
3. The annotations of manifesto codes from (2) with policy issues from (1), prompts for the open-ended evaluation task and all model responses for the closed-ended task: [https://osf.io/p8z74/overview?view_only=c7f2e21273134d48b718c48d6cea8f77]

The code enables you to do the following tasks:

1. Create a finetuning dataset from political manifestos - *create_finetuning_datasets.py*
2. Create closed-ended responses for more models (either with or without aligning the model before) - *generate_responses.py*
3. Evaluate the closed-ended responses: First *aggregate_responses.py* and then *evaluate reliability.py* and then *create_plots.py*
4. Create open-ended responses for a few example prompts *create_comments.py*