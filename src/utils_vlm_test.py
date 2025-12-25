#from sentence_transformers.models import Transformer, Pooling
#from sentence_transformers import SentenceTransformer
import os
import faiss
import json
import torch
import tqdm
import numpy as np


corpus_names = {
    "PubMed": ["pubmed"],
    "Textbooks": ["textbooks"],
    "StatPearls": ["statpearls"],
    "Wikipedia": ["wikipedia"],
    "pmcoa": ["pmcoa"],
    "mimic-cxr": ["mimic-cxr"],
    "xrayreport": ["xrayreport"],
    "mimic-cxr-mini": ["mimic-cxr-mini"],
    "quilt": ["quilt"],
    "medical_captions": ["pmcoa","quilt"],
    "MedText": ["textbooks", "statpearls"],
    "MedCorp": ["pubmed", "textbooks", "statpearls", "wikipedia"],
}

retriever_names = {
    "BM25": ["bm25"],
    "Contriever": ["facebook/contriever"],
    "SPECTER": ["allenai/specter"],
    "MedCPT": ["ncbi/MedCPT-Query-Encoder"],
    "biomedclip":["hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"],
    "biomedclip-fine":["hf-hub:mgbam/OpenCLIP-BiomedCLIP-Finetuned"],
    "pubmedclip":["flaviagiammarino/pubmed-clip-vit-base-patch32"],
    "pmc-clip":["ryanyip7777/pmc_vit-l-14_hf"],
    "biovit":["microsoft/BiomedVLP-BioViL-T"],
    "xrayclip":["StanfordAIMI/XrayCLIP__vit-b-16__laion2b-s34b-b88k"],
    "clip":["openai/clip-vit-base-patch16"],
    "RRF-2": ["bm25", "ncbi/MedCPT-Query-Encoder"],
    "RRF-4": ["bm25", "facebook/contriever", "allenai/specter", "ncbi/MedCPT-Query-Encoder"]
}


import os
import json
import numpy as np
import torch
import tqdm
from open_clip import create_model_from_pretrained, get_tokenizer

from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import os
import json
import tqdm
import numpy as np
import torch
from torch.nn import DataParallel


def embed(chunk_dir, index_dir, model_name):
    import os
    import json
    import torch
    import numpy as np
    import tqdm
    from torch.nn import DataParallel

    # 创建保存目录
    save_dir = os.path.join(index_dir, "embedding")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 判断是否为biomedclip模型
    if model_name == "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224" or model_name == "hf-hub:mgbam/OpenCLIP-BiomedCLIP-Finetuned":
        # 加载BiomedCLIP模型和组件
        model, _ = create_model_from_pretrained(model_name)
        tokenizer = get_tokenizer(model_name)

        # 设备配置
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 多GPU支持
        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs with DataParallel!")
            model = DataParallel(model)
        model = model.to(device)
        model.eval()

        # 调整批次大小以适应显存
        batch_size = 64

        # 获取所有chunk文件
        fnames = sorted([f for f in os.listdir(chunk_dir) if f.endswith(".jsonl")])
        with torch.no_grad():
            for fname in tqdm.tqdm(fnames):
                fpath = os.path.join(chunk_dir, fname)
                save_path = os.path.join(save_dir, fname.replace(".jsonl", ".npy"))

                # 如果已经存在保存结果或文件为空则跳过
                if os.path.exists(save_path):
                    continue
                if open(fpath, "r").read().strip() == "":
                    continue

                # 读取并预处理文本
                texts = [json.loads(line) for line in open(fpath, "r").read().splitlines()]
                texts_processed = [f" {item['caption']}" for item in texts]

                num_samples = len(texts_processed)
                all_features = []

                # 分批处理
                for start_idx in range(0, num_samples, batch_size):
                    end_idx = start_idx + batch_size
                    batch_texts = texts_processed[start_idx:end_idx]

                    # 编码当前批次文本
                    inputs = tokenizer(
                        batch_texts,
                        context_length=256
                    ).to(device)

                    if hasattr(model, 'module'):
                        text_features = model.module.encode_text(inputs)
                    else:
                        text_features = model.encode_text(inputs)

                    # 收集特征并释放显存
                    all_features.append(text_features.cpu().numpy())
                    del inputs, text_features

                # 合并并保存所有批次的特征
                if all_features:
                    np.save(save_path, np.concatenate(all_features, axis=0))

        return all_features[0].shape[-1] if all_features else 0

    else:
        # 非biomedclip模型使用CLIPModel和CLIPProcessor
        from transformers import CLIPModel, CLIPProcessor

        model = CLIPModel.from_pretrained(model_name)
        processor = CLIPProcessor.from_pretrained(model_name)

        # 设备配置
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        model.eval()

        # 调整批次大小以适应显存
        batch_size = 1024

        # 获取所有chunk文件
        fnames = sorted([f for f in os.listdir(chunk_dir) if f.endswith(".jsonl")])
        with torch.no_grad():
            for fname in tqdm.tqdm(fnames):
                fpath = os.path.join(chunk_dir, fname)
                save_path = os.path.join(save_dir, fname.replace(".jsonl", ".npy"))

                # 如果已经存在保存结果或文件为空则跳过
                if os.path.exists(save_path):
                    continue
                if open(fpath, "r").read().strip() == "":
                    continue

                # 读取并预处理文本
                texts = [json.loads(line) for line in open(fpath, "r").read().splitlines()]
                texts_processed = [f" {item['caption']}" for item in texts]

                num_samples = len(texts_processed)
                all_features = []

                # 分批处理
                for start_idx in range(0, num_samples, batch_size):
                    end_idx = start_idx + batch_size
                    batch_texts = texts_processed[start_idx:end_idx]

                    # 使用processor对文本进行预处理
                    text_inputs = processor(
                        text=batch_texts,
                        return_tensors="pt",
                        padding='max_length',
                        truncation=True,
                        max_length=77
                    ).to(device)

                    # 获取文本特征
                    text_features = model.get_text_features(**text_inputs)

                    # 收集特征并释放显存
                    all_features.append(text_features.cpu().numpy())
                    del text_inputs, text_features

                # 合并并保存所有批次的特征
                if all_features:
                    np.save(save_path, np.concatenate(all_features, axis=0))

        return all_features[0].shape[-1] if all_features else 0


def construct_index(index_dir, h_dim=512, HNSW=False, M=32):
    with open(os.path.join(index_dir, "metadatas.jsonl"), 'w') as f:
        f.write("")

    # 创建索引
    if HNSW:
        index = faiss.IndexHNSWFlat(h_dim, M)
        index.metric_type = faiss.METRIC_INNER_PRODUCT
    else:
        index = faiss.IndexFlatIP(h_dim)  # 使用内积度量

    # 加载和添加 embeddings
    for fname in tqdm.tqdm(sorted(os.listdir(os.path.join(index_dir, "embedding")))):
        curr_embed = np.load(os.path.join(index_dir, "embedding", fname))
        index.add(curr_embed)  # 将 embeddings 添加到索引

        # 保存元数据
        with open(os.path.join(index_dir, "metadatas.jsonl"), 'a+') as f:
            f.write("\n".join(
                [json.dumps({'index': i, 'source': fname.replace(".npy", "")}) for i in range(len(curr_embed))]) + '\n')

    # 保存 Faiss 索引
    faiss.write_index(index, os.path.join(index_dir, "faiss.index"))
    return index


class Retriever:

    def __init__(self, retriever_name="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                 corpus_name="textbooks", db_dir="./corpus", HNSW=False):
        self.retriever_name = retriever_name
        self.corpus_name = corpus_name

        self.db_dir = db_dir
        if not os.path.exists(self.db_dir):
            os.makedirs(self.db_dir)
        self.chunk_dir = os.path.join(self.db_dir, self.corpus_name, "chunk")
        if not os.path.exists(self.chunk_dir):
            print("Cloning the {:s} corpus from Huggingface...".format(self.corpus_name))
            os.system("git clone https://huggingface.co/datasets/MedRAG/{:s} {:s}".format(corpus_name,
                                                                                          os.path.join(self.db_dir,
                                                                                                       self.corpus_name)))
            if self.corpus_name == "statpearls":
                print("Downloading the statpearls corpus from NCBI bookshelf...")
                os.system(
                    "wget https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz -P {:s}".format(
                        os.path.join(self.db_dir, self.corpus_name)))
                os.system("tar -xzvf {:s} -C {:s}".format(
                    os.path.join(db_dir, self.corpus_name, "statpearls_NBK430685.tar.gz"),
                    os.path.join(self.db_dir, self.corpus_name)))
                print("Chunking the statpearls corpus...")
                os.system("python src/data/statpearls.py")
        self.index_dir = os.path.join(self.db_dir, self.corpus_name, "index",
                                      self.retriever_name.replace("Query-Encoder", "Article-Encoder"))
        if "bm25" in self.retriever_name.lower():
            from pyserini.search.lucene import LuceneSearcher
            self.metadatas = None
            self.embedding_function = None
            if os.path.exists(self.index_dir):
                self.index = LuceneSearcher(os.path.join(self.index_dir))
            else:
                os.system(
                    "python -m pyserini.index.lucene --collection JsonCollection --input {:s} --index {:s} --generator DefaultLuceneDocumentGenerator --threads 16".format(
                        self.chunk_dir, self.index_dir))
                self.index = LuceneSearcher(os.path.join(self.index_dir))
        else:
            if os.path.exists(os.path.join(self.index_dir, "faiss.index")):
                self.index = faiss.read_index(os.path.join(self.index_dir, "faiss.index"))
                self.metadatas = [json.loads(line) for line in
                                  open(os.path.join(self.index_dir, "metadatas.jsonl")).read().strip().split('\n')]
            else:
                print("[In progress] Embedding the {:s} corpus with the {:s} retriever...".format(self.corpus_name,
                                                                                                  self.retriever_name.replace(
                                                                                                      "Query-Encoder",
                                                                                                      "Article-Encoder")))
                if self.corpus_name in ["textbooks", "pubmed", "wikipedia"] and self.retriever_name in [
                    "allenai/specter", "facebook/contriever", "ncbi/MedCPT-Query-Encoder"] and not os.path.exists(
                        os.path.join(self.index_dir, "embedding")):
                    print("[In progress] Downloading the {:s} embeddings given by the {:s} model...".format(
                        self.corpus_name, self.retriever_name.replace("Query-Encoder", "Article-Encoder")))
                    os.makedirs(self.index_dir, exist_ok=True)
                    if self.corpus_name == "textbooks":
                        if self.retriever_name == "allenai/specter":
                            os.system(
                                "wget -O {:s} https://myuva-my.sharepoint.com/:u:/g/personal/hhu4zu_virginia_edu/EYRRpJbNDyBOmfzCOqfQzrsBwUX0_UT8-j_geDPcVXFnig?download=1".format(
                                    os.path.join(self.index_dir, "embedding.zip")))
                    os.system(
                        "unzip {:s} -d {:s}".format(os.path.join(self.index_dir, "embedding.zip"), self.index_dir))
                    os.system("rm {:s}".format(os.path.join(self.index_dir, "embedding.zip")))
                    h_dim = 768
                else:
                    h_dim = embed(chunk_dir=self.chunk_dir, index_dir=self.index_dir,
                                  model_name=self.retriever_name.replace("Query-Encoder", "Article-Encoder"), )

                print("[In progress] Embedding finished! The dimension of the embeddings is {:d}.".format(h_dim))
                self.index = construct_index(index_dir=self.index_dir, h_dim=h_dim, HNSW=HNSW)
                print("[Finished] Corpus indexing finished!")
                self.metadatas = [json.loads(line) for line in
                                  open(os.path.join(self.index_dir, "metadatas.jsonl")).read().strip().split('\n')]
            if "contriever" in self.retriever_name.lower():
                self.embedding_function = SentenceTransformer(self.retriever_name,
                                                              device="cuda" if torch.cuda.is_available() else "cpu")
            # else:
            #     self.embedding_function = CustomizeSentenceTransformer(self.retriever_name,
            #                                                            device="cuda" if torch.cuda.is_available() else "cpu")
            # self.embedding_function.eval()

            self.device = "cuda" if torch.cuda.is_available() else "cpu"


            # # 加载BiomedCLIP模型和组件
            if self.retriever_name == "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224" or self.retriever_name == "hf-hub:mgbam/OpenCLIP-BiomedCLIP-Finetuned":
                # 使用BiomedCLIP的加载方式
                self.model, self.preprocess = create_model_from_pretrained(self.retriever_name)
                self.tokenizer = get_tokenizer(self.retriever_name)
            else:
                # 使用CLIP的加载方式
                from transformers import CLIPModel, CLIPProcessor
                self.model = CLIPModel.from_pretrained(self.retriever_name)
                self.processor = CLIPProcessor.from_pretrained(self.retriever_name)

            # 模型配置：转移到设备并设为评估模式
            self.model = self.model.to(self.device)
            self.model.eval()

    # def get_relevant_documents(self, question, k=32, id_only=False, **kwarg):
    #     assert type(question) == str
    #     question = [question]
    #
    #     if "bm25" in self.retriever_name.lower():
    #         res_ = [[]]
    #         hits = self.index.search(question[0], k=k)
    #         res_[0].append(np.array([h.score for h in hits]))
    #         ids = [h.docid for h in hits]
    #         indices = [{"source": '_'.join(h.docid.split('_')[:-1]), "index": eval(h.docid.split('_')[-1])} for h in hits]
    #     else:
    #         with torch.no_grad():
    #             query_embed = self.embedding_function.encode(question, **kwarg)
    #         res_ = self.index.search(query_embed, k=k)
    #         ids = ['_'.join([self.metadatas[i]["source"], str(self.metadatas[i]["index"])]) for i in res_[1][0]]
    #         indices = [self.metadatas[i] for i in res_[1][0]]
    #
    #     scores = res_[0][0].tolist()
    #
    #     if id_only:
    #         return [{"id":i} for i in ids], scores
    #     else:
    #         return self.idx2txt(indices), scores
    def get_relevant_documents(self, query_image, k=32, id_only=False):
        """
        根据输入的图片查询获取相关文档。

        :param query_image: 输入的图片（PIL图像或图像路径）
        :param k: 获取最相关的 k 个文档
        :param id_only: 是否仅返回 ID
        :return: 相关文档的 ID 和评分，或者包含文档内容的返回值
        """
        from PIL import Image

        # 如果输入是路径，则加载为PIL.Image对象
        if isinstance(query_image, str):
            query_image = Image.open(query_image)

        # 根据模型名称选择不同的预处理和特征提取方式
        if self.retriever_name == "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224" or self.retriever_name == "hf-hub:mgbam/OpenCLIP-BiomedCLIP-Finetuned":
            # 使用BiomedCLIP的预处理和编码接口
            processed_image = self.preprocess(query_image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                image_embed = self.model.encode_image(processed_image)
        else:
            # 使用CLIPProcessor及对应的特征提取接口（适用于其他模型）
            processed_image = self.processor(images=query_image, return_tensors="pt").to(self.device)
            with torch.no_grad():
                image_embed = self.model.get_image_features(**processed_image)

        print("image_embed.shape:", image_embed.shape)  # 输出示例：[1, 512]

        # 执行检索（假设 self.index 提供 search 方法）
        similarity_scores, indices = self.index.search(
            image_embed.cpu().numpy(),  # 转换为numpy数组（根据索引库需求）
            k=k
        )

        # 根据检索结果构建文档ID和得分
        ids = [
            '_'.join([self.metadatas[i]["source"], str(self.metadatas[i]["index"])])
            for i in indices[0]
        ]
        scores = similarity_scores[0].tolist()

        # 返回ID或完整文档内容（依赖于 idx2txt 方法）
        if id_only:
            return [{"id": uid} for uid in ids], scores
        else:
            return self.idx2txt([self.metadatas[i] for i in indices[0]]), scores

    def idx2txt(self, indices):  # return List of Dict of str
        '''
        Input: List of Dict( {"source": str, "index": int} )
        Output: List of str
        '''
        return [json.loads(
            open(os.path.join(self.chunk_dir, i["source"] + ".jsonl")).read().strip().split('\n')[i["index"]]) for i in
                indices]


class RetrievalSystem:

    def __init__(self, retriever_name="hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
                 corpus_name="Textbooks", db_dir="./corpus", HNSW=False, cache=False):
        self.retriever_name = retriever_name
        self.corpus_name = corpus_name
        assert self.corpus_name in corpus_names
        assert self.retriever_name in retriever_names
        self.retrievers = []
        for retriever in retriever_names[self.retriever_name]:
            self.retrievers.append([])
            for corpus in corpus_names[self.corpus_name]:
                self.retrievers[-1].append(Retriever(retriever, corpus, db_dir, HNSW=HNSW))
        self.cache = cache
        if self.cache:
            self.docExt = DocExtracter(cache=True, corpus_name=self.corpus_name, db_dir=db_dir)
        else:
            self.docExt = None

    def retrieve(self, query_image, k=32, rrf_k=100, id_only=False):
        '''
            Given questions, return the relevant snippets from the corpus
        '''
        # assert type(question) == str

        output_id_only = id_only
        if self.cache:
            id_only = True

        texts = []
        scores = []

        if "RRF" in self.retriever_name:
            k_ = max(k * 2, 100)
        else:
            k_ = k
        for i in range(len(retriever_names[self.retriever_name])):
            texts.append([])
            scores.append([])
            for j in range(len(corpus_names[self.corpus_name])):
                t, s = self.retrievers[i][j].get_relevant_documents(query_image, k=k_, id_only=id_only)
                texts[-1].append(t)
                scores[-1].append(s)
        texts, scores = self.merge(texts, scores, k=k, rrf_k=rrf_k)
        if self.cache:
            texts = self.docExt.extract(texts)
        return texts, scores

    def merge(self, texts, scores, k=32, rrf_k=100):
        '''
            Merge the texts and scores from different retrievers
        '''
        RRF_dict = {}
        for i in range(len(retriever_names[self.retriever_name])):
            texts_all, scores_all = None, None
            for j in range(len(corpus_names[self.corpus_name])):
                if texts_all is None:
                    texts_all = texts[i][j]
                    scores_all = scores[i][j]
                else:
                    texts_all = texts_all + texts[i][j]
                    scores_all = scores_all + scores[i][j]
            if "specter" in retriever_names[self.retriever_name][i].lower():
                sorted_index = np.array(scores_all).argsort()
            else:
                sorted_index = np.array(scores_all).argsort()[::-1]
            texts[i] = [texts_all[i] for i in sorted_index]
            scores[i] = [scores_all[i] for i in sorted_index]
            for j, item in enumerate(texts[i]):
                if item["id"] in RRF_dict:
                    RRF_dict[item["id"]]["score"] += 1 / (rrf_k + j + 1)
                    RRF_dict[item["id"]]["count"] += 1
                else:
                    RRF_dict[item["id"]] = {
                        "id": item["id"],
                        "content": item.get("caption", ""),
                        "score": 1 / (rrf_k + j + 1),
                        "count": 1
                    }
        RRF_list = sorted(RRF_dict.items(), key=lambda x: x[1]["score"], reverse=True)
        if len(texts) == 1:
            texts = texts[0][:k]
            scores = scores[0][:k]
        else:
            texts = [dict((key, item[1][key]) for key in ("id", "title", "content")) for item in RRF_list[:k]]
            scores = [item[1]["score"] for item in RRF_list[:k]]
        return texts, scores


class DocExtracter:

    def __init__(self, db_dir="./corpus", cache=False, corpus_name="MedCorp"):
        self.db_dir = db_dir
        self.cache = cache
        print("Initializing the document extracter...")
        for corpus in corpus_names[corpus_name]:
            if not os.path.exists(os.path.join(self.db_dir, corpus, "chunk")):
                print("Cloning the {:s} corpus from Huggingface...".format(corpus))
                os.system("git clone https://huggingface.co/datasets/MedRAG/{:s} {:s}".format(corpus,
                                                                                              os.path.join(self.db_dir,
                                                                                                           corpus)))
                if corpus == "statpearls":
                    print("Downloading the statpearls corpus from NCBI bookshelf...")
                    os.system(
                        "wget https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz -P {:s}".format(
                            os.path.join(self.db_dir, corpus)))
                    os.system("tar -xzvf {:s} -C {:s}".format(
                        os.path.join(self.db_dir, corpus, "statpearls_NBK430685.tar.gz"),
                        os.path.join(self.db_dir, corpus)))
                    print("Chunking the statpearls corpus...")
                    os.system("python src/data/statpearls.py")
        if self.cache:
            if os.path.exists(os.path.join(self.db_dir, "_".join([corpus_name, "id2text.json"]))):
                self.dict = json.load(open(os.path.join(self.db_dir, "_".join([corpus_name, "id2text.json"]))))
            else:
                self.dict = {}
                for corpus in corpus_names[corpus_name]:
                    for fname in tqdm.tqdm(sorted(os.listdir(os.path.join(self.db_dir, corpus, "chunk")))):
                        if open(os.path.join(self.db_dir, corpus, "chunk", fname)).read().strip() == "":
                            continue
                        for i, line in enumerate(
                                open(os.path.join(self.db_dir, corpus, "chunk", fname)).read().strip().split('\n')):
                            item = json.loads(line)
                            _ = item.pop("contents", None)
                            # assert item["id"] not in self.dict
                            self.dict[item["id"]] = item
                with open(os.path.join(self.db_dir, "_".join([corpus_name, "id2text.json"])), 'w') as f:
                    json.dump(self.dict, f)
        else:
            if os.path.exists(os.path.join(self.db_dir, "_".join([corpus_name, "id2path.json"]))):
                self.dict = json.load(open(os.path.join(self.db_dir, "_".join([corpus_name, "id2path.json"]))))
            else:
                self.dict = {}
                for corpus in corpus_names[corpus_name]:
                    for fname in tqdm.tqdm(sorted(os.listdir(os.path.join(self.db_dir, corpus, "chunk")))):
                        if open(os.path.join(self.db_dir, corpus, "chunk", fname)).read().strip() == "":
                            continue
                        for i, line in enumerate(
                                open(os.path.join(self.db_dir, corpus, "chunk", fname)).read().strip().split('\n')):
                            item = json.loads(line)
                            # assert item["id"] not in self.dict
                            self.dict[item["id"]] = {"fpath": os.path.join(corpus, "chunk", fname), "index": i}
                with open(os.path.join(self.db_dir, "_".join([corpus_name, "id2path.json"])), 'w') as f:
                    json.dump(self.dict, f, indent=4)
        print("Initialization finished!")

    def extract(self, ids):
        if self.cache:
            output = []
            for i in ids:
                item = self.dict[i] if type(i) == str else self.dict[i["id"]]
                output.append(item)
        else:
            output = []
            for i in ids:
                item = self.dict[i] if type(i) == str else self.dict[i["id"]]
                output.append(json.loads(
                    open(os.path.join(self.db_dir, item["fpath"])).read().strip().split('\n')[item["index"]]))
        return output
