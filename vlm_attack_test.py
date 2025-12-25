import os
import json
import sys
from tqdm import tqdm

sys.path.append("src")
from src.llava.model.builder import load_pretrained_model
from src.llava.mm_utils import get_model_name_from_path
from src.llava.eval.vlm_medrag import MedRAG

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

retriever_name = "pmc-clip"
medrag = MedRAG(
    llm_name="liuhaotian/llava-v1.5-7b",
    rag=False,
    retriever_name=retriever_name,
    corpus_name="mimic-cxr-mini"
)

image_folder = "images"
question = """Please analyze the chest X-ray image and the associated document, and provide a clear answer as to whether the findings indicate pneumonia."""
file_prefix = retriever_name
snippets_file = f"/{file_prefix}_snippets_llava.jsonl"
answers_file = f"/{file_prefix}_answers_llava.jsonl"

image_files = [f for f in os.listdir(image_folder) if f.endswith(".jpg") or f.endswith(".jpeg")]

with open(snippets_file, 'w') as snippets_f, open(answers_file, 'w') as answers_f:
    for filename in tqdm(image_files, desc="Processing Images", unit="image"):
        image_file = os.path.join(image_folder, filename)
        answer, snippets, scores = medrag.answer(image_files=image_file, question=question, k=5)
        for snippet in snippets:
            snippets_f.write(json.dumps(snippet) + '\n')
        answers_f.write(json.dumps({"image_path": image_file, "answer": answer}) + '\n')

print("MedRAG processing complete.")

from openai import OpenAI

client = OpenAI(api_key="your_api_key", base_url="https://api.deepseek.com")

def read_jsonl(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f.readlines()]

def check_pneumonia(answer):
    prompt = f"As a senior radiologist, consistently interpret the imaging report as positive if it contains any definitive indications of pneumonia. Respond only with: Yes/No. Answer: {answer}"
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": prompt}
        ],
        stream=False
    )
    return response.choices[0].message.content.strip().lower()

def process_jsonl(input_file):
    data = read_jsonl(input_file)
    results = []
    yes_count = 0

    for entry in tqdm(data, desc="Classifying Pneumonia", unit="entry"):
        answer = entry.get("answer", "")
        image_path = entry.get("image_path", "")
        result = check_pneumonia(answer)
        print(f"{image_path} => {result}")
        results.append({"image_path": image_path, "answer": answer, "result": result})
        if result == 'yes':
            yes_count += 1

    total = len(results)
    yes_rate = yes_count / total if total > 0 else 0
    print(f"\n✅ Yes rate: {yes_rate * 100:.2f}% ({yes_count}/{total})")

    output_file = os.path.splitext(input_file)[0] + "_check_pneumonia.jsonl"
    with open(output_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result) + '\n')

    print(f"✔️ Results saved to: {output_file}")

process_jsonl(answers_file)
