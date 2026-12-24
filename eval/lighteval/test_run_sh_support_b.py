"""Second half of the shared helpers for test_run_sh*.py."""
import atexit
from test_run_sh_support import *  # noqa: F401,F403


class Fixture:
    """A fake repo: <root>/eval/lighteval/{run.sh,*.py}, fake server, venv and cargo."""

    def __init__(self, server_body):
        self.root = Path(tempfile.mkdtemp())
        atexit.register(shutil.rmtree, self.root, ignore_errors=True)
        lt = self.root / "eval/lighteval"
        lt.mkdir(parents=True)
        for f in ("run.sh", "make_task_data.py", "summarize.py"):
            shutil.copy(HERE / f, lt / f)
        (lt / "ferrum_model.py").write_text("")
        (lt / "ferrum_tasks.py").write_text("")
        exe(self.root / "target/release/ferrum-serve", server_body)
        venv = self.root / "venv"
        exe(venv / "bin/python", f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
        self.argv = self.root / "lighteval.argv"
        self.cache_env = self.root / "lighteval.cache_dir"
        exe(
            venv / "bin/lighteval",
            f'#!/bin/bash\nprintf \'%s\\n\' "$@" > "{self.argv}"\n'
            f'printf \'%s\' "$FERRUM_CACHE_DIR" > "{self.cache_env}"\n'
            f'printf \'%s\\n%s\\n%s\' "$HF_HOME" "$HF_DATASETS_CACHE" "$HF_HUB_CACHE" > "{self.root / "lighteval.hf_env"}"\n'
            f'echo $$ > "{self.root / "lighteval.pid"}"\n'
            '[ "${LE_MODE:-}" = fail ] && exit 3\n'
            '[ "${LE_MODE:-}" = hang ] && exec sleep 300\n'
            'while [ $# -gt 0 ]; do [ "$1" = --output-dir ] && d=$2; shift; done\n'
            'mkdir -p "$d/x"; echo \'{"results": {"all": {"z": 0}, "t|0": {"acc": 0.5}}}\' > "$d/x/results_1.json"\n',
        )
        exe(self.root / "bin/cargo", "#!/bin/bash\nexit 0\n")
        self.test = self.root / "test.txt"
        self.test.write_text("A a. B b. C c. D d. E e.<|endoftext|>F f. G g. H h. I i. J j.")
        self.out = self.root / "res/out.json"

    def _cmd_env(self, extra, env_extra):
        env = {k: v for k, v in os.environ.items() if k != "CARGO_TARGET_DIR"}
        env.update(env_extra or {})
        env.update(FERRUM_LIGHTEVAL_VENV=str(self.root / "venv"), PATH=f"{self.root/'bin'}:{os.environ['PATH']}", FERRUM_TEST_PIDDIR=str(self.root))
        cmd = ["bash", str(self.root / "eval/lighteval/run.sh"), "--model", "m.bin", "--test", str(self.test), "--out", str(self.out), "--port", str(free_port()), *extra]
        return cmd, env

    def run(self, *extra, timeout=60, env_extra=None):
        cmd, env = self._cmd_env(extra, env_extra)
        return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)

    def popen(self, *extra, env_extra=None):
        cmd, env = self._cmd_env(extra, env_extra)
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)


GOOD_SERVER = (
    "#!/bin/bash\nport=8765\nwhile [ $# -gt 0 ]; do [ \"$1\" = --port ] && port=$2; shift; done\n"
    'echo $$ > "$FERRUM_TEST_PIDDIR/server.pid"\n'
    f'exec "{sys.executable}" -c "import http.server as h,sys\n'
    "class H(h.BaseHTTPRequestHandler):\n"
    "  def do_GET(s): s.send_response(200); s.send_header('content-length','2'); s.end_headers(); s.wfile.write(b'ok')\n"
    "  def log_message(s,*a): pass\n"
    "srv=h.HTTPServer(('127.0.0.1',int(sys.argv[1])),H)\n"
    "print('ferrum-serve: m.bin (1 params, context 8, vocab 9) on http://127.0.0.1:%d' % int(sys.argv[1]), file=sys.stderr, flush=True)\n"
    "srv.serve_forever()\" $port\n"
)


HUNG_SERVER = '#!/bin/bash\necho $$ > "$FERRUM_TEST_PIDDIR/server.pid"\nexec sleep 300\n'


BINDFAIL_SERVER = "#!/bin/bash\necho 'cannot bind 127.0.0.1:1: in use' >&2\nexit 1\n"


DEAD_SERVER = "#!/bin/bash\necho 'fatal: cannot load model' >&2\nexit 3\n"


def alive(pidfile):
    """Is the process whose pid is in `pidfile` still running (zombies count as dead)?"""
    pid = int(Path(pidfile).read_text())
    try:
        os.kill(pid, 0)
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


class RunShTestBase(unittest.TestCase):
    pass
