"""Second half of the shared helpers for test_ferrum_model*.py."""
from test_ferrum_model_support import *  # noqa: F401,F403


class PrivateCacheRegressionBase(unittest.TestCase):
    """Regression: lighteval keys its sample cache by model config + docs, not by weights, and defaults

    to ~/.cache/huggingface/lighteval, so a second model was answered from the first one's cache."""

    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def setUp(self):
        self._env = dict(os.environ)
        os.environ["FERRUM_URL"] = f"http://127.0.0.1:{self.srv.server_port}"
        os.environ.pop("FERRUM_CACHE_DIR", None)
        SCALE[0] = 1.0

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self._env)
        SCALE[0] = 1.0

    def _model(self):
        from lighteval.models.custom.custom_model import CustomModelConfig
        return ferrum_model.FerrumModel(CustomModelConfig(model_name="ferrum", model_definition_file_path=ferrum_model.__file__))

    def _ll(self, m):
        return m.loglikelihood([Doc(query="q", choices=[" a", " bb"], gold_index=0, task_name="t_priv")])[0].logprobs
