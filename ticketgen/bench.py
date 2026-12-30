import json
import os
import io
import zipfile
import requests
import time
from pathlib import Path
from ticketgen.indexing.code_index import index_codebase
from ticketgen.indexing.code_search import search
from ticketgen.context_builder import build_context, build_system_prompt, build_prompt, reprompt_faulty_JSON_Ticket
from ticketgen.qwen_client import QwenClient
import lmstudio as lms
from ticketgen import config

class Benchmark:
    no_benchmarks = 0
    min_time_ticket = None
    average_time_ticket = 0.0
    max_time_ticket = 0.0
    file_prediction = 0.0
    hallucinated_file_rate = 0.0
    atleast_one_file_correct = 0.0

    average_indexing_time = 0.0

    correct_file_prediction = 0
    hallucinated_file_prediction = 0
    total_file_prediction = 0
    total_indexing_time = 0.0

    total_atleast_one_file_correct = 0


    def calculate_file_prediction(self):
        if self.total_file_prediction == 0:
            self.file_prediction = 0.0
            return
        self.file_prediction = self.correct_file_prediction / self.total_file_prediction

    def calculate_hallucinated_file_rate(self):
        if self.total_file_prediction == 0:
            self.hallucinated_file_prediction = 0.0
            return
        self.hallucinated_file_rate = self.hallucinated_file_prediction / self.total_file_prediction

    def calculate_atleast_one_file_correct(self):
        self.atleast_one_file_correct = self.total_atleast_one_file_correct / self.no_benchmarks
    
    def calculate_average_indexing_time(self):
        self.average_indexing_time = self.total_indexing_time / self.no_benchmarks

    def __str__(self):
        self.calculate_file_prediction()
        self.calculate_hallucinated_file_rate()
        self.calculate_atleast_one_file_correct()
        self.calculate_average_indexing_time()
        return (
            f"\nBenchmark: \n"
            f"      no_benchmarks={self.no_benchmarks} \n"
            f"      min_time_ticket={round(self.min_time_ticket, 2)} \n"
            f"      average_time_ticket={round(self.average_time_ticket, 2)} \n"
            f"      max_time_ticket={round(self.max_time_ticket, 2)} \n"
            f"      file_prediction={round(self.file_prediction, 2)} ({self.correct_file_prediction} / {self.total_file_prediction}) \n"
            f"      hallucinated_file_rate={round(self.hallucinated_file_rate, 2)} ({self.hallucinated_file_prediction} / {self.total_file_prediction})\n"
            f"      atleast_one_file_correct={round(self.atleast_one_file_correct, 2)} ({self.total_atleast_one_file_correct} / {self.no_benchmarks})\n"
            f"      total_indexing_time={round(self.total_indexing_time, 2)}\n"
            f"      average_indexing_time={round(self.average_indexing_time, 2)} ({round(self.total_indexing_time, 2)} / {self.no_benchmarks})\n"
        )

def download_doc2feat():
    BASE = "https://datasets-server.huggingface.co/rows"
    params = {
        "dataset": "Doc2Feat-bench/Doc2Feat-bench_Verified",
        "config": "default",
        "split": "test",
        "offset": 0,
        "length": 100,
    }

    rows = []
    for offset in (0, 100):
        params["offset"] = offset
        response = requests.get(BASE, params=params, timeout=30)
        response.raise_for_status()
        payload = response.json()
        rows.extend(item["row"] for item in payload.get("rows", []))

    with open("doc2feat.json", "w", encoding="utf-8") as file:
        json.dump(rows, file, ensure_ascii=False, indent=2)

    print(f"Doc2Feat succesfully saved to {config.PROJECT_ROOT}/doc2feat.json")

def load_dataset():
    doc2feat_file_path = f"{config.PROJECT_ROOT}/doc2feat.json"
    if not os.path.exists(doc2feat_file_path):
        print("Could not find the doc2feat.json file, downloading it!")
        download_doc2feat()

    with open(doc2feat_file_path, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    return dataset

def load_schema():
    if not os.path.exists(config.TICKET_SCHEMA):
        print(f"Could not find the {config.TICKET_SCHEMA}!")
        return

    with open(config.TICKET_SCHEMA, "r", encoding="utf-8") as file:
        schema = json.load(file)

    return schema

def get_repo_dir(data):
    repo_name = data["repo"].split("/")[1]
    return Path(f"{config.PROJECT_ROOT}/.cache/benchmark_repos/{repo_name}-{data['base_commit']}")

def download_repo(data):
    repo_dir_name = f"{data['repo'].split('/')[1]}-{data['base_commit']}"
    repo_dir = get_repo_dir(data)

    if os.path.exists(repo_dir):
        print(f"Repo {repo_dir_name} cached")
        return

    url = f"https://codeload.github.com/{data['repo']}/zip/{data['base_commit']}"
    dest = Path(f"{config.PROJECT_ROOT}/.cache/benchmark_repos")

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as zf:
        zf.extractall(dest)

def fetch_pull_request(html_url):
    pull_requests = f"{config.PROJECT_ROOT}/.cache/pull_request"

    repo = html_url.split("github.com/")[1]
    pull_id = repo.split("pull/")[1]
    repo_name = repo.split("pull/")[0]

    try:
        with open(f"{pull_requests}/{repo_name}{pull_id}.txt", encoding='utf-8') as f:
            print("Using cached pull request")
            return f.read()
    except FileNotFoundError as e:
        url = f"https://api.github.com/repos/{repo_name}pulls/{pull_id}"
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        response_json = response.json()

        path = Path(f"{pull_requests}/{repo_name}")
        path.mkdir(parents=True, exist_ok=True)
        with open(f"{pull_requests}/{repo_name}{pull_id}.txt", "w", encoding='utf-8') as f:
            f.write("title:")
            f.write(response_json["title"])
            f.write("body:")
            f.write(response_json["body"])

        return f"title: {response_json['title']}  body: {response_json['body']}"

def generate_ticket(model, schema, data):
    repo_dir = get_repo_dir(data)
    #request = fetch_pull_request(data["html_url"])
    request = data["problem_statement"]

    start_index = time.time()
    index_codebase(repo_dir)
    hits = search(repo_dir, request)
    end_index = time.time()
    index_time = end_index - start_index

    start_ticket = time.time()
    ticket = None

    if config.LMS:
        system_prompt = build_system_prompt(build_context(hits))
        chat = lms.Chat(system_prompt)
        chat.add_user_message(request)

        raw_ticket = model.respond(chat, on_message=chat.append, response_format=schema)
        ticket = raw_ticket.parsed
    else:
        qwen = QwenClient()
        prompt = build_prompt(request, build_context(hits))
        raw_ticket = qwen.generate_response(prompt)
        try:
            ticket = json.loads(raw_ticket)
        except Exception as e:
            prompt = reprompt_faulty_JSON_Ticket(raw_ticket)
            raw_ticket = qwen.generate_response(prompt)
            ticket = json.loads(raw_ticket)

    end_ticket = time.time()
    ticket_time = end_ticket - start_ticket

    return {"ticket": ticket, "ticket_time": ticket_time, "index_time": index_time}

def get_affected_ticket_files(ticket_files, data):
    affected_files = set()

    for diff in ("feature_patch", "test_patch"):
        patch = data.get(diff)
        for file in ticket_files:
            if f"a/{file}" in patch or f"b/{file}" in patch:
                affected_files.add(file)

    for diff in ("doc_changes", "mask_doc_diff"):
        for entry in data.get(diff):
            path = entry.get("path")
            meta = entry.get("metadata")
            for file in ticket_files:
                if file == path or f"a/{file}" in meta or f"b/{file}" in meta:
                    affected_files.add(file)

    return affected_files

def benchmark_file_prediction(ticket, data):
    ticket_files = set(ticket.get("files"))
    if len(ticket_files) == 0:
        return {"correct": 0, "total": 0}

    affected_ticket_files = get_affected_ticket_files(ticket_files, data)
    return {"correct": len(affected_ticket_files), "total": len(ticket_files)}

def benchmark_hallucinated_files(ticket, data):
    ticket_files = set(ticket.get("files"))
    repo_dir = get_repo_dir(data)
    if len(ticket_files) == 0:
        return 0

    changed_files = get_affected_ticket_files(ticket_files, data)
    
    no_hallucinated_files = 0
    for file in ticket_files:
        if file not in changed_files and not (repo_dir / file).exists():
            no_hallucinated_files += 1

    return no_hallucinated_files

def benchmark_atleast_one_file_correct(ticket, data):
    ticket_files = set(ticket.get("files"))

    affected_ticket_files = get_affected_ticket_files(ticket_files, data)
    return 1 if affected_ticket_files else 0

def main():
    selected_model = None

    if config.LMS:
        lms.configure_default_client(config.LMS_SERVER_API_HOST)

        if not lms.Client.is_valid_api_host(config.LMS_SERVER_API_HOST):
            print("No LM Studio API server instance found at {config.LMS_SERVER_API_HOST}")
            return

        loaded_models = lms.list_loaded_models()
        selected_model = None

        print("Available LMS models:")
        for idx, model in enumerate(loaded_models):
            print(f"     {model.identifier}")
            if model.identifier == config.LMS_MODEL:
                selected_model = loaded_models[idx]
        print("")

        if not selected_model:
            print(f"The selected model '{config.LMS_MODEL}' was not found!")
            return

    schema = load_schema()
    start = time.time()
    
    benchmark = Benchmark()
    dataset = load_dataset()

    print("The following tests, will be skipped during a none LMS benchmark due to too long context.")
    print("If using LMS, make sure to have atleast 32k context length!\n")
    for test_data in dataset:
        if len(test_data["problem_statement"]) >= 8000:
            print(test_data["instance_id"])
    print("")

    for test_data in dataset:
        if not config.LMS and len(test_data["problem_statement"]) >= 8000:
            continue

        print("---------------------------------")
        print(f"Benchmarking {test_data["instance_id"]}, \n{round(benchmark.no_benchmarks / len(dataset) * 100, 1)}% done with the benchmark.")
        print("--------------------------------- \n")

        download_repo(test_data)

        ticket_data = generate_ticket(selected_model, schema, test_data)
        ticket = ticket_data["ticket"]

        ticket_time = ticket_data["ticket_time"]
        benchmark.total_indexing_time += ticket_data["index_time"]

        benchmark.no_benchmarks += 1

        if benchmark.min_time_ticket is None or ticket_time < benchmark.min_time_ticket:
            benchmark.min_time_ticket = ticket_time
        if ticket_time > benchmark.max_time_ticket:
            benchmark.max_time_ticket = ticket_time

        benchmark.average_time_ticket = ((benchmark.no_benchmarks - 1) * benchmark.average_time_ticket + ticket_time) / benchmark.no_benchmarks

        file_prediction = benchmark_file_prediction(ticket, test_data)

        benchmark.correct_file_prediction += file_prediction["correct"]
        benchmark.total_file_prediction += file_prediction["total"]

        benchmark.hallucinated_file_prediction += benchmark_hallucinated_files(ticket, test_data)

        benchmark.total_atleast_one_file_correct += benchmark_atleast_one_file_correct(ticket, test_data)

        print(benchmark)

    end = time.time()
    print(f"Execution time: {end - start:.4f} seconds")


if __name__ == '__main__':
    main()