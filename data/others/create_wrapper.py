from pathlib import Path


def write_wrapper_script(source_file: str, output_file: str) -> Path:
    source = Path(source_file).expanduser().resolve()
    output = Path(output_file).expanduser().resolve()

    if not source.exists():
        raise FileNotFoundError(f"Source file not found: {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    link_folder = str(source.parent)

    wrapper_code = f'''from pathlib import Path
import importlib.util
import sys

SOURCE_FILE = r"{source}"
LINK_FOLDER = r"{link_folder}"

if str(LINK_FOLDER) not in sys.path:
    sys.path.append(LINK_FOLDER)


def load_source_module():
    spec = importlib.util.spec_from_file_location("source_module", SOURCE_FILE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {{SOURCE_FILE}}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main():
    module = load_source_module()
    print("Loaded source file:", SOURCE_FILE)
    print("Linked folder:", LINK_FOLDER)
    return module


if __name__ == "__main__":
    main()
'''

    output.write_text(wrapper_code, encoding="utf-8")
    print(f"Created wrapper file: {output}")
    return output


if __name__ == "__main__":
    source_path = r"C:\Users\nguye\Desktop\Brunel University\SMART-HEAT\Src\2. Real time GUI code.py"
    output_path = r"C:\Users\nguye\Desktop\Brunel University\SMART-HEAT\Src\wrapper_runner.py"
    write_wrapper_script(source_path, output_path)
