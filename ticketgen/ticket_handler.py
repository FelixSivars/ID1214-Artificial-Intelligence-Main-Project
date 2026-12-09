import pathlib
from gitignore_filter import git_ignore_filter

def filter_codebase_files(path):
    custom_filter = [
        "*.git",
        "node_modules/**",
        "__pycache__/**",
        "package-lock.json",
        "*.png",
        "*.jpg",
        "*.jpeg",
        "*.gif",
        "*.webp",
        "*.svg",
        "*.ico",
        "*.pdf",
        "*.zip",
        "*.tar",
        "*.gz",
        "*.exe",
    ]

    files = git_ignore_filter(path, custom_patterns=custom_filter)

    for file in files:
        print(pathlib.Path(str(path.absolute()) + "\\" + file).exists(), file)    
