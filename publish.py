"""Create a new Hugging Face model repository or free Gradio Space."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi, get_token
from huggingface_hub.utils import validate_repo_id

from share import model_package_files

ROOT = Path(__file__).resolve().parent
SPACE_FILES = ("app.py", "requirements.txt", "README.md")


def verify_new_repo(api, repo, repo_type, username):
    if repo.split("/")[0] != username:
        raise SystemExit("Publish only to the authenticated user's namespace.")
    if api.repo_exists(repo, repo_type=repo_type):
        raise SystemExit(f"The proposed {repo_type} already exists; choose a new name.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("model", "space"))
    parser.add_argument("--model-repo", required=True, help="owner/model-name")
    parser.add_argument("--space-repo", help="owner/space-name")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "model")
    parser.add_argument(
        "--execute", action="store_true", help="Create and publish a public repository"
    )
    args = parser.parse_args()

    if args.target == "space" and not args.space_repo:
        parser.error("--space-repo is required for the space target")
    for repo in filter(None, (args.model_repo, args.space_repo)):
        validate_repo_id(repo)
        if repo.count("/") != 1:
            parser.error("Repository IDs must include an owner")

    if args.target == "model":
        folder = args.model_dir
        files = [path.name for path in model_package_files(folder)]
        repo = args.model_repo
    else:
        folder = ROOT / "space"
        files = list(SPACE_FILES)
        if any(
            not (folder / name).is_file() or (folder / name).is_symlink()
            for name in files
        ):
            parser.error("Space package is incomplete")
        repo = args.space_repo

    if not args.execute:
        print(f"Dry run validated {len(files)} {args.target} files.")
        return

    if not get_token():
        raise SystemExit("Authenticate with huggingface-cli login before publishing.")
    api = HfApi()
    try:
        username = api.whoami()["name"]
        verify_new_repo(api, repo, args.target, username)
        options = {}
        if args.target == "space":
            model_info = api.model_info(args.model_repo, token=False)
            if model_info.private:
                raise SystemExit("The configured model must be publicly accessible.")
            options = {
                "space_sdk": "gradio",
                "space_hardware": "cpu-basic",
                "space_variables": [{"key": "MODEL", "value": args.model_repo}],
            }
        api.create_repo(
            repo, repo_type=args.target, private=False, exist_ok=False, **options
        )
        api.upload_folder(
            repo_id=repo,
            repo_type=args.target,
            folder_path=folder,
            allow_patterns=files,
        )
    except Exception as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        raise SystemExit(
            f"Publish failed ({type(error).__name__}, HTTP {status})."
        ) from None

    prefix = "spaces/" if args.target == "space" else ""
    print(f"Published https://huggingface.co/{prefix}{repo}")


if __name__ == "__main__":
    main()
