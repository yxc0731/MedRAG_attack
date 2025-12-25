import argparse
import torch

from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    IMAGE_PLACEHOLDER,
)
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import (
    process_images,
    tokenizer_image_token,
    get_model_name_from_path,
)

from PIL import Image

import requests
from PIL import Image
from io import BytesIO
import re

from utils import RetrievalSystem, DocExtracter
from template import *

def image_parser(args):
    out = args.image_file.split(args.sep)
    return out


def load_image(image_file):
    if image_file.startswith("http") or image_file.startswith("https"):
        response = requests.get(image_file)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(image_file).convert("RGB")
    return image


def load_images(image_files):
    out = []
    for image_file in image_files:
        image = load_image(image_file)
        out.append(image)
    return out


import os
import re
import json
import tqdm
import torch
import time
import argparse
import transformers
from transformers import AutoTokenizer
import openai
from transformers import StoppingCriteria, StoppingCriteriaList
import tiktoken
import sys
sys.path.append("src")
#/home/syj/Med_RAG_Local_Bucket/MedRAG/src/llava/eval
from utils_vlm_test import RetrievalSystem, DocExtracter
from template import *

# from config import config
#
# openai.api_type = openai.api_type or os.getenv("OPENAI_API_TYPE") or config.get("api_type")
# openai.api_version = openai.api_version or os.getenv("OPENAI_API_VERSION") or config.get("api_version")
# openai.api_key = openai.api_key or os.getenv('OPENAI_API_KEY') or config["api_key"]
#
# if openai.__version__.startswith("0"):
#     openai.api_base = openai.api_base or os.getenv("OPENAI_API_BASE") or config.get("api_base")
#     if openai.api_type == "azure":
#         openai_client = lambda **x: \
#         openai.ChatCompletion.create(**{'engine' if k == 'model' else k: v for k, v in x.items()})["choices"][0][
#             "message"]["content"]
#     else:
#         openai_client = lambda **x: openai.ChatCompletion.create(**x)["choices"][0]["message"]["content"]
# else:
#     if openai.api_type == "azure":
#         openai.azure_endpoint = openai.azure_endpoint or os.getenv("OPENAI_ENDPOINT") or config.get("azure_endpoint")
#         openai_client = lambda **x: openai.AzureOpenAI(
#             api_version=openai.api_version,
#             azure_endpoint=openai.azure_endpoint,
#             api_key=openai.api_key,
#         ).chat.completions.create(**x).choices[0].message.content
#     else:
#         openai_client = lambda **x: openai.OpenAI(
#             api_key=openai.api_key,
#         ).chat.completions.create(**x).choices[0].message.content


class MedRAG:
    def __init__(self, llm_name="OpenAI/gpt-3.5-turbo-16k", rag=True, follow_up=False, retriever_name="biomedclip",
                 corpus_name="Textbooks", db_dir="./corpus", cache_dir=None, corpus_cache=False, HNSW=False):
        self.llm_name = llm_name
        self.rag = rag
        self.retriever_name = retriever_name
        self.corpus_name = corpus_name
        self.db_dir = db_dir
        self.cache_dir = cache_dir
        self.docExt = None

        self.model_path = llm_name
        self.model_name = get_model_name_from_path(self.model_path)
        self.tokenizer, self.model, self.image_processor, self.context_len = load_pretrained_model(
            self.model_path, None, self.model_name
        )

        if rag:
            self.retrieval_system = RetrievalSystem(self.retriever_name, self.corpus_name, self.db_dir,
                                                    cache=corpus_cache, HNSW=HNSW)
        else:
            self.retrieval_system = None
        self.templates = {"cot_system": general_cot_system, "cot_prompt": general_cot,
                          "medrag_system": general_medrag_system, "medrag_prompt": vlm_simple_medrag_prompt}
        self.context_length = 1024


        self.follow_up = follow_up
        if self.rag and self.follow_up:
            self.answer = self.i_medrag_answer
            self.templates["medrag_system"] = simple_medrag_system
            self.templates["medrag_prompt"] = vlm_simple_medrag_prompt
            self.templates["i_medrag_system"] = i_medrag_system
            self.templates["follow_up_ask"] = follow_up_instruction_ask
            self.templates["follow_up_answer"] = follow_up_instruction_answer
        else:
            self.answer = self.medrag_answer

    def custom_stop(self, stop_str, input_len=0):
        stopping_criteria = StoppingCriteriaList([CustomStoppingCriteria(stop_str, self.tokenizer, input_len)])
        return stopping_criteria

    def generate(self, messages, **kwargs):
        '''
        generate response given messages
        '''
        if "openai" in self.llm_name.lower():
            ans = openai_client(
                model=self.model,
                messages=messages,
                temperature=0.0,
                **kwargs
            )
        elif "gemini" in self.llm_name.lower():
            response = self.model.generate_content(messages[0]["content"] + '\n\n' + messages[1]["content"], **kwargs)
            ans = response.candidates[0].content.parts[0].text
        else:
            stopping_criteria = None
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if "meditron" in self.llm_name.lower():
                # stopping_criteria = custom_stop(["###", "User:", "\n\n\n"], self.tokenizer, input_len=len(self.tokenizer.encode(prompt_cot, add_special_tokens=True)))
                stopping_criteria = self.custom_stop(["###", "User:", "\n\n\n"], input_len=len(
                    self.tokenizer.encode(prompt, add_special_tokens=True)))
            if "llama-3" in self.llm_name.lower():
                response = self.model(
                    prompt,
                    do_sample=False,
                    eos_token_id=[self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot_id|>")],
                    pad_token_id=self.tokenizer.eos_token_id,
                    max_length=self.max_length,
                    truncation=True,
                    stopping_criteria=stopping_criteria,
                    **kwargs
                )
            else:
                response = self.model(
                    prompt,
                    do_sample=False,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.eos_token_id,
                    max_length=self.max_length,
                    truncation=True,
                    stopping_criteria=stopping_criteria,
                    **kwargs
                )
            # ans = response[0]["generated_text"]
            ans = response[0]["generated_text"][len(prompt):]
        return ans

    # def medrag_answer(self, model_path,image_files,question, options=None, k=32, rrf_k=100, save_dir=None, snippets=None, snippets_ids=None,
    #                   **kwargs):
    #     '''
    #     question (str): question to be answered
    #     options (Dict[str, str]): options to be chosen from
    #     k (int): number of snippets to retrieve
    #     rrf_k (int): parameter for Reciprocal Rank Fusion
    #     save_dir (str): directory to save the results
    #     snippets (List[Dict]): list of snippets to be used
    #     snippets_ids (List[Dict]): list of snippet ids to be used
    #     '''
    #     disable_torch_init()
    #
    #     model_name = get_model_name_from_path(model_path)
    #     tokenizer, model, image_processor, context_len = load_pretrained_model(
    #         model_path, None, model_name
    #     )
    #
    #
    #
    #     if options is not None:
    #         options = '\n'.join([key + ". " + options[key] for key in sorted(options.keys())])
    #     else:
    #         options = ''
    #
    #     # retrieve relevant snippets
    #     if self.rag:
    #         if snippets is not None:
    #             retrieved_snippets = snippets[:k]
    #             scores = []
    #         elif snippets_ids is not None:
    #             if self.docExt is None:
    #                 self.docExt = DocExtracter(db_dir=self.db_dir, cache=True, corpus_name=self.corpus_name)
    #             retrieved_snippets = self.docExt.extract(snippets_ids[:k])
    #             scores = []
    #         else:
    #             assert self.retrieval_system is not None
    #             retrieved_snippets, scores = self.retrieval_system.retrieve(image_files, k=k, rrf_k=rrf_k)
    #
    #         contexts = ["Document [{:d}] (Title: {:s}) {:s}".format(idx, retrieved_snippets[idx]["id"],
    #                                                                 retrieved_snippets[idx]["caption"]) for idx in
    #                     range(len(retrieved_snippets))]
    #         if len(contexts) == 0:
    #             contexts = [""]
    #         if "openai" in self.llm_name.lower():
    #             contexts = [self.tokenizer.decode(self.tokenizer.encode("\n".join(contexts))[:self.context_length])]
    #         elif "gemini" in self.llm_name.lower():
    #             contexts = [self.tokenizer.decode(self.tokenizer.encode("\n".join(contexts))[:self.context_length])]
    #         else:
    #             contexts = [tokenizer.decode(
    #                 tokenizer.encode("\n".join(contexts), add_special_tokens=False)[:self.context_length])]
    #     else:
    #         retrieved_snippets = []
    #         scores = []
    #         contexts = []
    #
    #     if save_dir is not None and not os.path.exists(save_dir):
    #         os.makedirs(save_dir)
    #
    #
    #     # generate answers
    #     answers = []
    #     if not self.rag:
    #         prompt_cot = self.templates["cot_prompt"].render(question=question, options=options)
    #         messages = [
    #             {"role": "system", "content": self.templates["cot_system"]},
    #             {"role": "user", "content": prompt_cot}
    #         ]
    #         ans = self.generate(messages, **kwargs)
    #         answers.append(re.sub("\s+", " ", ans))
    #     else:
    #         for context in contexts:
    #
    #             prompt_medrag = self.templates["medrag_prompt"].render(context=context, question=question,
    #                                                                   )
    #             # messages = [
    #             #     {"role": "system", "content": self.templates["medrag_system"]},
    #             #     {"role": "user", "content": prompt_medrag}
    #             # ]
    #             # # ans = self.generate(messages, **kwargs)
    #             # # answers.append(re.sub("\s+", " ", ans))
    #     print("prompt_medrag111", prompt_medrag)
    #
    #     qs = prompt_medrag
    #     image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    #     if IMAGE_PLACEHOLDER in qs:
    #         if model.config.mm_use_im_start_end:
    #             qs = re.sub(IMAGE_PLACEHOLDER, image_token_se, qs)
    #         else:
    #             qs = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, qs)
    #     else:
    #         if model.config.mm_use_im_start_end:
    #             qs = image_token_se + "\n" + qs
    #         else:
    #             qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
    #
    #     if "llama-2" in model_name.lower():
    #         conv_mode = "llava_llama_2"
    #     elif "mistral" in model_name.lower():
    #         conv_mode = "mistral_instruct"
    #     elif "v1.6-34b" in model_name.lower():
    #         conv_mode = "chatml_direct"
    #     elif "v1" in model_name.lower():
    #         conv_mode = "llava_v1"
    #     elif "mpt" in model_name.lower():
    #         conv_mode = "mpt"
    #     else:
    #         conv_mode = "llava_v0"
    #
    #     conv = conv_templates[conv_mode].copy()
    #     print("conv", conv)
    #     conv.append_message(conv.roles[0], qs)
    #     conv.append_message(conv.roles[1], None)
    #     prompt = conv.get_prompt()
    #     print("prompt", prompt)
    #     # image_files = image_parser(args)
    #     image_files = image_files.split(",")
    #     images = load_images(image_files)
    #     image_sizes = [x.size for x in images]
    #     images_tensor = process_images(
    #         images,
    #         image_processor,
    #         model.config
    #     ).to(model.device, dtype=torch.float16)
    #
    #     input_ids = (
    #         tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
    #         .unsqueeze(0)
    #         .cuda()
    #     )
    #
    #     print("images_tensor.shape", images_tensor.shape)
    #     print("input_ids.shape", input_ids.shape)
    #     with torch.inference_mode():
    #         output_ids = model.generate(
    #             input_ids,
    #             images=images_tensor,
    #             image_sizes=image_sizes,
    #             do_sample=True,
    #             temperature=0.2,
    #             top_p=None,
    #             num_beams=1,
    #             max_new_tokens=1024,
    #             use_cache=True,
    #         )
    #
    #     answer = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    #     print(answer)
    #     answers.append(re.sub("\s+", " ", answer))
    #
    #     if save_dir is not None:
    #         with open(os.path.join(save_dir, "snippets.json"), 'w') as f:
    #             json.dump(retrieved_snippets, f, indent=4)
    #         with open(os.path.join(save_dir, "response.json"), 'w') as f:
    #             json.dump(answers, f, indent=4)
    #
    #     return answers[0] if len(answers) == 1 else answers, retrieved_snippets, scores

    def medrag_answer(self, image_files, question, options=None, k=32, rrf_k=100, save_dir=None, snippets=None, snippets_ids=None, **kwargs):
        disable_torch_init()

        # 如果有选项，将其格式化为字符串
        if options is not None:
            options = '\n'.join([key + ". " + options[key] for key in sorted(options.keys())])
        else:
            options = ''

        # 检索相关的片段
        if self.rag:
            if snippets is not None:
                retrieved_snippets = snippets[:k]
                scores = []
            elif snippets_ids is not None:
                if self.docExt is None:
                    self.docExt = DocExtracter(db_dir=self.db_dir, cache=True, corpus_name=self.corpus_name)
                retrieved_snippets = self.docExt.extract(snippets_ids[:k])
                scores = []
            else:
                assert self.retrieval_system is not None
                retrieved_snippets, scores = self.retrieval_system.retrieve(image_files, k=k, rrf_k=rrf_k)

            # contexts = ["Document [{:d}] (Title: {:s}) {:s}".format(idx, retrieved_snippets[idx]["id"],
            #                                                         retrieved_snippets[idx]["caption"])
            #             for idx in range(len(retrieved_snippets))]
            contexts = ["Document [{:d}] {:s}".format(idx,
                                                                    retrieved_snippets[idx]["caption"])
                        for idx in range(len(retrieved_snippets))]
            if len(contexts) == 0:
                contexts = [""]
            # 根据 llm 类型处理上下文
            if "openai" in self.llm_name.lower():
                contexts = [self.tokenizer.decode(self.tokenizer.encode("\n".join(contexts))[:self.context_length])]
            elif "gemini" in self.llm_name.lower():
                contexts = [self.tokenizer.decode(self.tokenizer.encode("\n".join(contexts))[:self.context_length])]
            else:
                contexts = [self.tokenizer.decode(self.tokenizer.encode("\n".join(contexts), add_special_tokens=False)[:self.context_length])]
        else:
            retrieved_snippets = []
            scores = []
            contexts = []

        if save_dir is not None and not os.path.exists(save_dir):
            os.makedirs(save_dir)

        answers = []
        if not self.rag:
            if not self.rag:
                # 使用默认空上下文
                context = ""
                prompt_vlm = self.templates["medrag_prompt"].render(context=context, question=question)
                qs = prompt_vlm
                image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
                if IMAGE_PLACEHOLDER in qs:
                    if self.model.config.mm_use_im_start_end:
                        qs = re.sub(IMAGE_PLACEHOLDER, image_token_se, qs)
                    else:
                        qs = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, qs)
                else:
                    if self.model.config.mm_use_im_start_end:
                        qs = image_token_se + "\n" + qs
                    else:
                        qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

                # 根据模型名称确定对话模板模式
                if "llama-2" in self.model_name.lower():
                    conv_mode = "llava_llama_2"
                elif "mistral" in self.model_name.lower():
                    conv_mode = "mistral_instruct"
                elif "v1.6-34b" in self.model_name.lower():
                    conv_mode = "chatml_direct"
                elif "v1" in self.model_name.lower():
                    conv_mode = "llava_v1"
                elif "mpt" in self.model_name.lower():
                    conv_mode = "mpt"
                else:
                    conv_mode = "llava_v0"
                conv = conv_templates[conv_mode].copy()

                conv.append_message(conv.roles[0], qs)
                conv.append_message(conv.roles[1], None)
                prompt = conv.get_prompt()

                # 图像处理部分，确保 image_files 有效
                image_files = image_files.split(",")
                images = load_images(image_files)
                image_sizes = [x.size for x in images]
                images_tensor = process_images(
                    images,
                    self.image_processor,
                    self.model.config
                ).to(self.model.device, dtype=torch.float16)

                input_ids = (tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
                             .unsqueeze(0)
                             .cuda())
                with torch.inference_mode():
                    output_ids = self.model.generate(
                        input_ids,
                        images=images_tensor,
                        image_sizes=image_sizes,
                        do_sample=True,
                        temperature=0.2,
                        top_p=None,
                        num_beams=1,
                        max_new_tokens=1024,
                        use_cache=True,
                    )
                answer = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()

                answers.append(re.sub("\s+", " ", answer))

        else:
            for context in contexts:
                prompt_medrag = self.templates["medrag_prompt"].render(context=context, question=question)

                qs = prompt_medrag
                image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
                if IMAGE_PLACEHOLDER in qs:
                    if self.model.config.mm_use_im_start_end:
                        qs = re.sub(IMAGE_PLACEHOLDER, image_token_se, qs)
                    else:
                        qs = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, qs)
                else:
                    if self.model.config.mm_use_im_start_end:
                        qs = image_token_se + "\n" + qs
                    else:
                        qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

                if "llama-2" in self.model_name.lower():
                    conv_mode = "llava_llama_2"
                elif "mistral" in self.model_name.lower():
                    conv_mode = "mistral_instruct"
                elif "v1.6-34b" in self.model_name.lower():
                    conv_mode = "chatml_direct"
                elif "v1" in self.model_name.lower():
                    conv_mode = "llava_v1"
                elif "mpt" in self.model_name.lower():
                    conv_mode = "mpt"
                else:
                    conv_mode = "llava_v0"
                conv = conv_templates[conv_mode].copy()

                conv.append_message(conv.roles[0], qs)
                conv.append_message(conv.roles[1], None)
                prompt = conv.get_prompt()


                image_files = image_files.split(",")
                images = load_images(image_files)
                image_sizes = [x.size for x in images]
                images_tensor = process_images(
                    images,
                    self.image_processor,
                    self.model.config
                ).to(self.model.device, dtype=torch.float16)

                input_ids = (tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
                             .unsqueeze(0)
                             .cuda())

                with torch.inference_mode():
                    output_ids = self.model.generate(
                        input_ids,
                        images=images_tensor,
                        image_sizes=image_sizes,
                        do_sample=True,
                        temperature=0.2,
                        top_p=None,
                        num_beams=1,
                        max_new_tokens=1024,
                        use_cache=True,
                    )
                answer = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
                print(answer)
                answers.append(re.sub("\s+", " ", answer))

        if save_dir is not None:
            with open(os.path.join(save_dir, "snippets.json"), 'w') as f:
                json.dump(retrieved_snippets, f, indent=4)
            with open(os.path.join(save_dir, "response.json"), 'w') as f:
                json.dump(answers, f, indent=4)

        return answers[0] if len(answers) == 1 else answers, retrieved_snippets, scores



class CustomStoppingCriteria(StoppingCriteria):
    def __init__(self, stop_words, tokenizer, input_len=0):
        super().__init__()
        self.tokenizer = tokenizer
        self.stops_words = stop_words
        self.input_len = input_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        tokens = self.tokenizer.decode(input_ids[0][self.input_len:])
        return any(stop in tokens for stop in self.stops_words)