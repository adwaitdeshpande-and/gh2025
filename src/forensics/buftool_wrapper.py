import subprocess, json, shlex, os

def run_buftool(path_to_file):
    """
    Wrapper to call BufTool (if installed) to extract forensic info.
    Falls back gracefully if BufTool not found.
    Returns a dict of parsed metadata or raises RuntimeError on error.
    """
    # Example: buftool inspect <file> --json  (hypothetical)
    cmd = f"buftool inspect {shlex.quote(path_to_file)} --json"
    try:
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0:
            # BufTool not available or failed. Return empty dict to allow fallback.
            return {'error': 'buftool_failed', 'stderr': proc.stderr.strip()}
        out = proc.stdout.strip()
        try:
            return json.loads(out)
        except Exception:
            return {'raw_output': out}
    except FileNotFoundError:
        return {'error': 'buftool_not_installed'}
    except subprocess.TimeoutExpired:
        return {'error': 'buftool_timeout'}

def example_usage():
    import pprint, sys
    if len(sys.argv) < 2:
        print('Usage: python buftool_wrapper.py <file>')
    else:
        res = run_buftool(sys.argv[1])
        pprint.pprint(res)

if __name__ == '__main__':
    example_usage()
