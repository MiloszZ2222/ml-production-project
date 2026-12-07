from pathlib import Path
from unittest.mock import Mock, patch

import requests
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "ui" / "app.py"


def test_streamlit_prediction():
    """Streamlit sends house data to FastAPI and displays the price."""

    mock_response = Mock()
    mock_response.json.return_value = {"predicted_price": 206048.0}

    with patch("requests.post", return_value=mock_response) as mock_post:
        at = AppTest.from_file(str(APP_PATH)).run()
        assert not at.exception

        at.button[0].click().run()

        assert not at.exception
        mock_post.assert_called_once()

        args, kwargs = mock_post.call_args

        assert args[0].endswith("/predict")
        assert len(kwargs["json"]) == 79
        assert kwargs["timeout"] == 30
        assert at.metric[0].value == "$206,048"


def test_streamlit_api_timeout():
    """Streamlit shows an error when the backend times out."""

    with patch(
        "requests.post",
        side_effect=requests.exceptions.Timeout,
    ):
        at = AppTest.from_file(str(APP_PATH)).run()
        at.button[0].click().run()

        assert not at.exception
        assert any("did not respond" in error.value for error in at.error)
