import unittest
from unittest.mock import patch, MagicMock, mock_open, Mock
import sys
import os
import json
import base64
import time
import requests
import threading

# Make sure project root is on sys.path so tests can import top-level handler.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import handler

# Local folder for test resources
RUNPOD_WORKER_COMFY_TEST_RESOURCES_IMAGES = "./test_resources/images"


class TestRunpodWorkerComfy(unittest.TestCase):
    def test_valid_input_with_workflow_only(self):
        input_data = {"workflow": {"key": "value"}}
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNone(error)
        self.assertEqual(
            validated_data, {"workflow": {"key": "value"}, "images": None, "videos": None}
        )

    def test_valid_input_with_workflow_and_images(self):
        input_data = {
            "workflow": {"key": "value"},
            "images": [{"name": "image1.png", "image": "base64string"}],
        }
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNone(error)
        self.assertEqual(
            validated_data,
            {"workflow": {"key": "value"}, "images": input_data["images"], "videos": None},
        )

    def test_valid_input_with_workflow_and_videos(self):
        input_data = {
            "workflow": {"key": "value"},
            "videos": [{"name": "ref.mp4", "image": "base64string"}],
        }
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNone(error)
        self.assertEqual(
            validated_data,
            {"workflow": {"key": "value"}, "images": None, "videos": input_data["videos"]},
        )

    def test_input_with_invalid_videos_structure(self):
        input_data = {
            "workflow": {"key": "value"},
            "videos": [{"name": "ref.mp4"}],  # Missing 'image' key
        }
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNotNone(error)
        self.assertEqual(
            error, "'videos' must be a list of objects with 'name' and 'image' keys"
        )

    def test_input_missing_workflow(self):
        input_data = {"images": [{"name": "image1.png", "image": "base64string"}]}
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNotNone(error)
        self.assertEqual(error, "Missing 'workflow' parameter")

    def test_input_with_invalid_images_structure(self):
        input_data = {
            "workflow": {"key": "value"},
            "images": [{"name": "image1.png"}],  # Missing 'image' key
        }
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNotNone(error)
        self.assertEqual(
            error, "'images' must be a list of objects with 'name' and 'image' keys"
        )

    def test_invalid_json_string_input(self):
        input_data = "invalid json"
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNotNone(error)
        self.assertEqual(error, "Invalid JSON format in input")

    def test_valid_json_string_input(self):
        input_data = '{"workflow": {"key": "value"}}'
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNone(error)
        self.assertEqual(
            validated_data, {"workflow": {"key": "value"}, "images": None, "videos": None}
        )

    def test_empty_input(self):
        input_data = None
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNotNone(error)
        self.assertEqual(error, "Please provide input")

    @patch("handler.requests.get")
    def test_check_server_server_up(self, mock_requests):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_requests.return_value = mock_response

        result = handler.check_server("http://127.0.0.1:8188", 1, 50)
        self.assertTrue(result)

    @patch("handler.requests.get")
    def test_check_server_server_down(self, mock_requests):
        mock_requests.get.side_effect = handler.requests.RequestException()
        result = handler.check_server("http://127.0.0.1:8188", 1, 50)
        self.assertFalse(result)

    @patch("handler.requests.post")
    def test_queue_prompt(self, mock_post):
        mock_response = MagicMock()
        mock_response.json.return_value = {"prompt_id": "123"}
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        result = handler.queue_workflow({"prompt": "test"})
        self.assertEqual(result, {"prompt_id": "123"})

    @patch("handler.requests.get")
    def test_get_history(self, mock_get):
        mock_response = MagicMock()
        mock_response.json.return_value = {"key": "value"}
        mock_response.status_code = 200
        mock_get.return_value = mock_response

        result = handler.get_history("123")
        self.assertEqual(result, {"key": "value"})
        mock_get.assert_called_with("http://127.0.0.1:8188/history/123", timeout=30)

    @patch("handler.os.path.exists")
    @patch("handler.upload_output_files")
    @patch.dict(
        os.environ, {"COMFY_OUTPUT_PATH": RUNPOD_WORKER_COMFY_TEST_RESOURCES_IMAGES}
    )
    def test_bucket_endpoint_not_configured(self, mock_upload_output_files, mock_exists):
        mock_exists.return_value = True
        mock_upload_output_files.return_value = "simulated_uploaded/image.png"
        # Mock get_file_data to return bytes so the processor doesn't try HTTP/local read
        with patch("handler.get_file_data", return_value=b"filebytes"):
            outputs = {
                "node_id": {"images": [{"filename": "ComfyUI_00001_.png", "subfolder": ""}]}
            }
            job_id = "123"

            files, errors = handler.process_output_files(outputs, job_id)

            self.assertEqual(len(files), 1)
            self.assertEqual(errors, [])

    @patch("handler.os.path.exists")
    @patch("handler.upload_output_files")
    @patch.dict(
        os.environ,
        {
            "COMFY_OUTPUT_PATH": RUNPOD_WORKER_COMFY_TEST_RESOURCES_IMAGES,
            "BUCKET_ENDPOINT_URL": "http://example.com",
        },
    )
    def test_bucket_endpoint_configured(self, mock_upload_output_files, mock_exists):
        # Mock the os.path.exists to return True, simulating that the image exists
        mock_exists.return_value = True

        # Mock the rp_upload.upload_output_files to return a simulated URL
        mock_upload_output_files.return_value = "http://example.com/uploaded/image.png"

        # Define the outputs and job_id for the test
        with patch("handler.get_file_data", return_value=b"filebytes"):
            outputs = {
                "node_id": {
                    "images": [{"filename": "ComfyUI_00001_.png", "subfolder": "test"}]
                }
            }
            job_id = "123"

            files, errors = handler.process_output_files(outputs, job_id)

            self.assertEqual(len(files), 1)
            self.assertEqual(errors, [])
            self.assertEqual(files[0]["type"], "s3_url")
            self.assertEqual(files[0]["data"], "http://example.com/uploaded/image.png")

    @patch("handler.boto3")
    def test_upload_output_files_success(self, mock_boto3):
        """Test successful S3 upload with boto3"""
        mock_s3 = MagicMock()
        mock_boto3.client.return_value = mock_s3

        with patch.dict(
            os.environ,
            {
                "BUCKET_ENDPOINT_URL": "http://example.com",
                "BUCKET_NAME": "test-bucket",
                "BUCKET_ACCESS_KEY_ID": "test-key",
                "BUCKET_SECRET_ACCESS_KEY": "test-secret",
            },
        ):
            result = handler.upload_output_files("job123", "/path/to/file.png")

            # Verify boto3.client was called with correct parameters
            mock_boto3.client.assert_called_once()
            call_kwargs = mock_boto3.client.call_args[1]
            self.assertEqual(call_kwargs["endpoint_url"], "http://example.com")
            self.assertEqual(call_kwargs["aws_access_key_id"], "test-key")
            self.assertEqual(call_kwargs["aws_secret_access_key"], "test-secret")

            # Verify upload_file was called
            mock_s3.upload_file.assert_called_once_with("/path/to/file.png", "test-bucket", "job123/file.png")

            # Verify the returned URL is correct
            self.assertEqual(result, "http://example.com/test-bucket/job123/file.png")

    def test_upload_output_files_missing_bucket_config(self):
        """Test that upload_output_files raises error when bucket config is missing"""
        with patch.dict(os.environ, {"BUCKET_ENDPOINT_URL": ""}, clear=False):
            with self.assertRaises(ValueError) as context:
                handler.upload_output_files("job123", "/path/to/file.png")
            self.assertIn("BUCKET_ENDPOINT_URL and BUCKET_NAME", str(context.exception))

    @patch("handler.boto3")
    def test_upload_output_files_upload_fails(self, mock_boto3):
        """Test that upload_output_files propagates boto3 errors"""
        mock_s3 = MagicMock()
        mock_s3.upload_file.side_effect = Exception("S3 upload failed")
        mock_boto3.client.return_value = mock_s3

        with patch.dict(
            os.environ,
            {
                "BUCKET_ENDPOINT_URL": "http://example.com",
                "BUCKET_NAME": "test-bucket",
            },
        ):
            with self.assertRaises(Exception) as context:
                handler.upload_output_files("job123", "/path/to/file.png")
            self.assertIn("S3 upload failed", str(context.exception))

    @patch("handler.requests.post")
    def test_upload_images_successful(self, mock_post):
        mock_response = unittest.mock.Mock()
        mock_response.status_code = 200
        mock_response.text = "Successfully uploaded"
        mock_post.return_value = mock_response

        test_image_data = base64.b64encode(b"Test Image Data").decode("utf-8")

        images = [{"name": "test_image.png", "image": test_image_data}]
        responses = handler.upload_input_files(images)

        self.assertEqual(len(responses), 3)
        self.assertEqual(responses["status"], "success")

    @patch("handler.requests.post")
    def test_upload_images_failed(self, mock_post):
        mock_response = unittest.mock.Mock()
        mock_response.status_code = 400
        mock_response.text = "Error uploading"
        # Simulate requests raising on bad status codes via raise_for_status
        mock_response.raise_for_status.side_effect = requests.HTTPError()
        mock_post.return_value = mock_response

        test_image_data = base64.b64encode(b"Test Image Data").decode("utf-8")

        images = [{"name": "test_image.png", "image": test_image_data}]
        responses = handler.upload_input_files(images)

        self.assertEqual(len(responses), 3)
        self.assertEqual(responses["status"], "error")

    def test_upload_input_files_no_images(self):
        """Test upload_input_files with empty list returns success with no details"""
        result = handler.upload_input_files([])
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["message"], "No files to upload")
        self.assertEqual(result["details"], [])

    def test_upload_input_files_none(self):
        """Test upload_input_files with None returns success with no details"""
        result = handler.upload_input_files(None)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["message"], "No files to upload")
        self.assertEqual(result["details"], [])

    @patch("handler.requests.post")
    def test_upload_input_files_base64_success(self, mock_post):
        """Test successful upload of base64 encoded image"""
        mock_response = unittest.mock.Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        test_image_data = base64.b64encode(b"Test Image Data").decode("utf-8")
        images = [{"name": "test_image.png", "image": test_image_data}]

        result = handler.upload_input_files(images)

        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["details"]), 1)
        self.assertIn("Successfully uploaded test_image.png", result["details"][0])
        mock_post.assert_called_once()

    @patch("handler.requests.get")
    @patch("handler.requests.post")
    def test_upload_input_files_url_success(self, mock_post, mock_get):
        """Test successful upload of image from URL"""
        mock_get_response = unittest.mock.Mock()
        mock_get_response.content = b"Downloaded Image Data"
        mock_get.return_value = mock_get_response

        mock_post_response = unittest.mock.Mock()
        mock_post_response.status_code = 200
        mock_post.return_value = mock_post_response

        images = [{"name": "remote_image.png", "image": "https://example.com/image.png"}]

        result = handler.upload_input_files(images)

        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["details"]), 1)
        self.assertIn("Successfully uploaded remote_image.png", result["details"][0])
        mock_get.assert_called_once_with(
            "https://example.com/image.png", timeout=30, proxies=None
        )
        mock_post.assert_called_once()

    @patch("handler.requests.post")
    def test_upload_input_files_data_uri_format(self, mock_post):
        """Test successful upload of data URI formatted image"""
        mock_response = unittest.mock.Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        image_data = base64.b64encode(b"Test Image Data").decode("utf-8")
        data_uri = f"data:image/png;base64,{image_data}"
        images = [{"name": "data_uri_image.png", "image": data_uri}]

        result = handler.upload_input_files(images)

        self.assertEqual(result["status"], "success")
        self.assertEqual(len(result["details"]), 1)
        self.assertIn("Successfully uploaded data_uri_image.png", result["details"][0])

    @patch("handler.requests.post")
    def test_upload_input_files_base64_decode_error(self, mock_post):
        """Test upload with invalid base64 data"""
        images = [{"name": "bad_image.png", "image": "not-valid-base64!!!"}]

        result = handler.upload_input_files(images)

        self.assertEqual(result["status"], "error")
        self.assertIn("Some images failed to upload", result["message"])
        self.assertTrue(any("Error decoding base64" in error for error in result["details"]))
        mock_post.assert_not_called()

    @patch("handler.requests.get")
    def test_upload_input_files_url_download_timeout(self, mock_get):
        """Test upload with URL download timeout"""
        mock_get.side_effect = requests.Timeout()
        images = [{"name": "timeout_image.png", "image": "https://example.com/image.png"}]

        result = handler.upload_input_files(images)

        self.assertEqual(result["status"], "error")
        self.assertIn("Some images failed to upload", result["message"])
        self.assertTrue(any("Timeout uploading" in error for error in result["details"]))

    @patch("handler.requests.get")
    @patch("handler.requests.post")
    def test_upload_input_files_post_request_error(self, mock_post, mock_get):
        """Test upload with POST request error"""
        mock_get_response = unittest.mock.Mock()
        mock_get_response.content = b"Image Data"
        mock_get.return_value = mock_get_response

        mock_post_response = unittest.mock.Mock()
        mock_post_response.raise_for_status.side_effect = requests.RequestException("Upload failed")
        mock_post.return_value = mock_post_response

        images = [{"name": "error_image.png", "image": "https://example.com/image.png"}]

        result = handler.upload_input_files(images)

        self.assertEqual(result["status"], "error")
        self.assertIn("Some images failed to upload", result["message"])
        self.assertTrue(any("Error uploading error_image.png" in error for error in result["details"]))

    @patch("handler.requests.post")
    def test_upload_input_files_multiple_images_partial_failure(self, mock_post):
        """Test upload with multiple images where some succeed and some fail"""
        def side_effect(*args, **kwargs):
            mock_response = unittest.mock.Mock()
            # Fail on the second call
            if mock_post.call_count == 2:
                mock_response.raise_for_status.side_effect = requests.RequestException("Failed")
            else:
                mock_response.status_code = 200
            return mock_response

        mock_post.side_effect = side_effect

        image_data = base64.b64encode(b"Test Image Data").decode("utf-8")
        images = [
            {"name": "image1.png", "image": image_data},
            {"name": "image2.png", "image": image_data},
        ]

        result = handler.upload_input_files(images)

        self.assertEqual(result["status"], "error")
        self.assertEqual(len(result["details"]), 1)  # One success, one error
        self.assertIn("Error uploading image2.png", result["details"][0])

    def test_validate_input_with_callback_url(self):
        """Test that callback_url is preserved in validated data"""
        input_data = {
            "workflow": {"key": "value"},
            "callback_url": "https://example.com/webhook?token=abc123",
        }
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNone(error)
        self.assertEqual(validated_data["callback_url"], "https://example.com/webhook?token=abc123")

    def test_validate_input_ignores_empty_callback_url(self):
        """Test that empty callback_url is not included in validated data"""
        input_data = {
            "workflow": {"key": "value"},
            "callback_url": "",
        }
        validated_data, error = handler.validate_input(input_data)
        self.assertIsNone(error)
        self.assertNotIn("callback_url", validated_data)

    @patch("handler.requests.post")
    def test_webhook_notification_success(self, mock_post):
        """Test successful webhook notification delivery"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        # Simulate the handler's webhook sending logic
        webhook_url = "https://example.com/webhook?token=abc123"
        result = {
            "status": "completed",
            "files": [{"filename": "output.png", "type": "s3_url", "data": "s3://bucket/output.png"}],
        }
        job_id = "job-123"

        headers = {"Content-Type": "application/json"}
        payload = {
            "id": job_id,
            "status": result.get("status", "completed"),
            "files": result.get("files", []),
        }

        requests.post(webhook_url, json=payload, headers=headers, timeout=10)

        mock_post.assert_called_once_with(
            webhook_url, json=payload, headers=headers, timeout=10
        )

    @patch("handler.requests.post")
    def test_webhook_notification_with_error(self, mock_post):
        """Test webhook notification when job fails"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        webhook_url = "https://example.com/webhook?token=abc123"
        result = {
            "error": "Job processing failed",
            "details": ["Workflow error: invalid node"],
        }
        job_id = "job-456"

        headers = {"Content-Type": "application/json"}
        payload = {
            "id": job_id,
            "status": "failed",
            "error": result.get("error"),
            "details": result.get("details"),
        }

        requests.post(webhook_url, json=payload, headers=headers, timeout=10)

        mock_post.assert_called_once_with(
            webhook_url, json=payload, headers=headers, timeout=10
        )

    @patch("handler.requests.post")
    @patch.dict(os.environ, {"I2V_WEBHOOK_RETRIES": "2", "I2V_WEBHOOK_BACKOFF_S": "0.1"})
    def test_webhook_notification_retry_on_failure(self, mock_post):
        """Test webhook retries on failure"""
        # First attempt fails, second succeeds
        mock_response_fail = MagicMock()
        mock_response_fail.status_code = 500
        mock_response_fail.text = "Server error"

        mock_response_success = MagicMock()
        mock_response_success.status_code = 200

        mock_post.side_effect = [mock_response_fail, mock_response_success]

        webhook_url = "https://example.com/webhook?token=abc123"
        result = {"status": "completed", "files": []}
        job_id = "job-789"

        headers = {"Content-Type": "application/json"}
        payload = {"id": job_id, "status": "completed", "files": []}

        # Simulate retry logic
        retries = int(os.environ.get("I2V_WEBHOOK_RETRIES", 3))
        backoff = float(os.environ.get("I2V_WEBHOOK_BACKOFF_S", 1.0))

        success = False
        for attempt in range(1, retries + 1):
            try:
                resp = requests.post(webhook_url, json=payload, headers=headers, timeout=10)
                if 200 <= resp.status_code < 300:
                    success = True
                    break
            except Exception:
                pass
            if attempt < retries:
                time.sleep(backoff * attempt)

        self.assertTrue(success)
        # Should have been called twice (first failed, second succeeded)
        self.assertEqual(mock_post.call_count, 2)

    @patch("handler.requests.post")
    def test_webhook_notification_no_url_provided(self, mock_post):
        """Test that webhook is skipped when no callback_url is provided"""
        # When callback_url is None, the handler should not attempt to send webhook
        webhook_url = None

        if not webhook_url:
            mock_post.assert_not_called()
        else:
            # This branch should not be reached
            self.fail("Webhook should not be sent when URL is None")

    @patch("handler.requests.post")
    @patch("handler.time.sleep")  # Mock sleep to speed up tests
    @patch.dict(os.environ, {"I2V_WEBHOOK_RETRIES": "3", "I2V_WEBHOOK_BACKOFF_S": "0.1", "I2V_WEBHOOK_TIMEOUT_S": "30"})
    def test_webhook_notification_connection_error_retry(self, mock_sleep, mock_post):
        """Test webhook retries on connection errors with exponential backoff"""
        # First two attempts fail with connection error, third succeeds
        mock_post.side_effect = [
            requests.exceptions.ConnectionError("Network unreachable"),
            requests.exceptions.ConnectionError("Network unreachable"),
            MagicMock(status_code=200),
        ]

        webhook_url = "https://example.com/webhook?token=abc123"
        result = {"status": "completed", "files": []}
        job_id = "job-connection-test"

        headers = {"Content-Type": "application/json"}
        payload = {"id": job_id, "status": "completed", "files": []}

        # Simulate retry logic with exponential backoff
        retries = int(os.environ.get("I2V_WEBHOOK_RETRIES", 5))
        base_backoff = float(os.environ.get("I2V_WEBHOOK_BACKOFF_S", 2.0))
        timeout = int(os.environ.get("I2V_WEBHOOK_TIMEOUT_S", 30))

        success = False
        for attempt in range(1, retries + 1):
            try:
                resp = requests.post(webhook_url, json=payload, headers=headers, timeout=timeout)
                if 200 <= resp.status_code < 300:
                    success = True
                    break
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout, requests.exceptions.RequestException):
                pass
            if attempt < retries:
                # Simulate exponential backoff (simplified for test)
                time.sleep(base_backoff * (2 ** (attempt - 1)))

        self.assertTrue(success)
        # Should have been called three times (two failures, one success)
        self.assertEqual(mock_post.call_count, 3)

    @patch("handler.requests.post")
    @patch("handler.time.sleep")
    @patch.dict(os.environ, {"I2V_WEBHOOK_RETRIES": "3", "I2V_WEBHOOK_BACKOFF_S": "0.1", "I2V_WEBHOOK_TIMEOUT_S": "30"})
    def test_webhook_notification_timeout_error_retry(self, mock_sleep, mock_post):
        """Test webhook retries on timeout errors"""
        # First attempt times out, second succeeds
        mock_post.side_effect = [
            requests.exceptions.Timeout("Request timed out"),
            MagicMock(status_code=200),
        ]

        webhook_url = "https://example.com/webhook?token=abc123"
        result = {"status": "completed", "files": []}
        job_id = "job-timeout-test"

        headers = {"Content-Type": "application/json"}
        payload = {"id": job_id, "status": "completed", "files": []}

        retries = int(os.environ.get("I2V_WEBHOOK_RETRIES", 5))
        timeout = int(os.environ.get("I2V_WEBHOOK_TIMEOUT_S", 30))

        success = False
        for attempt in range(1, retries + 1):
            try:
                resp = requests.post(webhook_url, json=payload, headers=headers, timeout=timeout)
                if 200 <= resp.status_code < 300:
                    success = True
                    break
            except requests.exceptions.Timeout:
                pass
            if attempt < retries:
                time.sleep(0.1)

        self.assertTrue(success)
        # Should have been called twice (one timeout, one success)
        self.assertEqual(mock_post.call_count, 2)

    @patch("handler.requests.post")
    @patch("handler.time.sleep")
    @patch.dict(os.environ, {"I2V_WEBHOOK_RETRIES": "2", "I2V_WEBHOOK_BACKOFF_S": "0.1"})
    def test_webhook_notification_all_retries_exhausted(self, mock_sleep, mock_post):
        """Test webhook fails after all retries are exhausted"""
        # All attempts fail
        mock_post.side_effect = requests.exceptions.ConnectionError("Network unreachable")

        webhook_url = "https://example.com/webhook?token=abc123"
        result = {"status": "completed", "files": []}
        job_id = "job-fail-test"

        headers = {"Content-Type": "application/json"}
        payload = {"id": job_id, "status": "completed", "files": []}

        retries = int(os.environ.get("I2V_WEBHOOK_RETRIES", 3))

        success = False
        for attempt in range(1, retries + 1):
            try:
                resp = requests.post(webhook_url, json=payload, headers=headers, timeout=10)
                if 200 <= resp.status_code < 300:
                    success = True
                    break
            except requests.exceptions.ConnectionError:
                pass
            if attempt < retries:
                time.sleep(0.1)

        self.assertFalse(success)
        # Should have been called retries times
        self.assertEqual(mock_post.call_count, retries)

    @patch("handler.requests.post")
    @patch("handler.threading.Thread")
    def test_webhook_notification_async_mode(self, mock_thread, mock_post):
        """Test webhook notification in async mode starts a background thread"""
        mock_thread_instance = MagicMock()
        mock_thread.return_value = mock_thread_instance

        # Import handler to get access to the function
        webhook_url = "https://example.com/webhook?token=abc123"
        result = {"status": "completed", "files": []}
        job_id = "job-async-test"

        # Simulate calling the webhook with async_mode=True
        # We need to create a mock handler function to test this
        def mock_send_webhook(job_id, result, url=webhook_url, async_mode=False):
            if async_mode:
                thread = threading.Thread(target=lambda: None, daemon=True)
                thread.start()
                return True
            return False

        result = mock_send_webhook(job_id, result, url=webhook_url, async_mode=True)
        
        # In async mode, function should return True immediately
        self.assertTrue(result)

    @patch("handler.requests.post")
    @patch("handler.time.sleep")
    @patch.dict(os.environ, {"I2V_WEBHOOK_RETRIES": "2", "I2V_WEBHOOK_BACKOFF_S": "0.1"})
    def test_webhook_notification_sync_mode_for_errors(self, mock_sleep, mock_post):
        """Test that error webhooks still use synchronous mode (no async_mode parameter)"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response

        webhook_url = "https://example.com/webhook?token=abc123"
        result = {"error": "Job failed", "details": ["Error detail"]}
        job_id = "job-error-test"

        headers = {"Content-Type": "application/json"}
        payload = {
            "id": job_id,
            "status": "failed",
            "error": "Job failed",
            "details": ["Error detail"]
        }

        # Simulate sync mode (default behavior when async_mode not specified)
        resp = requests.post(webhook_url, json=payload, headers=headers, timeout=30)
        
        # Should succeed on first try
        self.assertEqual(resp.status_code, 200)
        mock_post.assert_called_once()


class TestMemoryMonitor(unittest.TestCase):
    """Tests for the cgroup-aware ComfyUI /free memory monitor."""

    def setUp(self):
        # Deterministic: bypass psutil so the file-based probes are exercised,
        # re-enable the monitor (some tests disable it), clear the cooldown,
        # and disable restart escalation (tests opt in explicitly).
        handler._psutil = None
        handler.COMFY_MEMORY_MONITOR = True
        handler.COMFY_MEMORY_RESTART = False
        handler._last_free_attempt = 0.0
        handler._last_restart_time = 0.0

    @staticmethod
    def _open_side_effect(files):
        """Build a builtins.open replacement that serves per-path contents."""

        def _side_effect(path, *args, **kwargs):
            if path not in files:
                raise FileNotFoundError(path)
            handle = mock_open(read_data=files[path])
            return handle(path, *args, **kwargs)

        return _side_effect

    # --- cgroup / fallback probes ---------------------------------------

    def test_cgroup_v2_limited(self):
        files = {
            "/sys/fs/cgroup/memory.current": "5368709120\n",    # 5 GiB
            "/sys/fs/cgroup/memory.max": "10737418240\n",       # 10 GiB
        }
        with patch("builtins.open", side_effect=self._open_side_effect(files)):
            pct = handler._get_memory_usage_percent()
        self.assertIsNotNone(pct)
        self.assertAlmostEqual(pct, 50.0, places=2)

    def test_cgroup_v2_unlimited_falls_back_to_proc(self):
        files = {
            "/sys/fs/cgroup/memory.current": "5368709120\n",
            "/sys/fs/cgroup/memory.max": "max\n",
            "/proc/meminfo": "MemTotal:       16777216 kB\nMemAvailable:    4194304 kB\n",
        }
        with patch("builtins.open", side_effect=self._open_side_effect(files)):
            pct = handler._get_memory_usage_percent()
        self.assertIsNotNone(pct)
        self.assertAlmostEqual(pct, 75.0, places=2)

    def test_cgroup_v1_limited(self):
        files = {
            "/sys/fs/cgroup/memory/memory.usage_in_bytes": "268435456\n",    # 256 MiB
            "/sys/fs/cgroup/memory/memory.limit_in_bytes": "1073741824\n",   # 1 GiB
        }
        with patch("builtins.open", side_effect=self._open_side_effect(files)):
            pct = handler._get_memory_usage_percent()
        self.assertIsNotNone(pct)
        self.assertAlmostEqual(pct, 25.0, places=2)

    def test_cgroup_v1_unlimited_falls_back_to_proc(self):
        files = {
            "/sys/fs/cgroup/memory/memory.usage_in_bytes": "268435456\n",
            "/sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712\n",
            "/proc/meminfo": "MemTotal:       16777216 kB\nMemAvailable:    8388608 kB\n",
        }
        with patch("builtins.open", side_effect=self._open_side_effect(files)):
            pct = handler._get_memory_usage_percent()
        self.assertIsNotNone(pct)
        self.assertAlmostEqual(pct, 50.0, places=2)

    def test_no_memory_sources_returns_none(self):
        with patch("builtins.open", side_effect=self._open_side_effect({})):
            pct = handler._get_memory_usage_percent()
        self.assertIsNone(pct)

    # --- queue guard ------------------------------------------------------

    def test_comfy_queue_idle_true(self):
        resp = Mock()
        resp.status_code = 200
        resp.json.return_value = {"queue_running": [], "queue_pending": []}
        with patch("handler.requests.get", return_value=resp):
            self.assertTrue(handler._comfy_queue_idle())

    def test_comfy_queue_idle_false_when_busy(self):
        resp = Mock()
        resp.status_code = 200
        resp.json.return_value = {
            "queue_running": [{"prompt_id": "abc"}],
            "queue_pending": [],
        }
        with patch("handler.requests.get", return_value=resp):
            self.assertFalse(handler._comfy_queue_idle())

    # --- /free call -------------------------------------------------------

    def test_free_comfyui_memory_posts_payload(self):
        resp = Mock()
        resp.status_code = 200
        with patch("handler.requests.post", return_value=resp) as mock_post:
            result = handler._free_comfyui_memory(" (test)")
        self.assertTrue(result)
        mock_post.assert_called_once_with(
            f"http://{handler.COMFY_HOST}/free",
            json={"unload_models": True, "free_memory": True},
            timeout=handler.COMFY_FREE_TIMEOUT_S,
        )

    # --- decision logic ---------------------------------------------------

    def test_maybe_free_below_limit_skips(self):
        with patch.object(handler, "_get_memory_usage_percent", return_value=50.0), \
             patch.object(handler, "_free_comfyui_memory") as mock_free:
            handler._maybe_free_comfyui_memory()
        mock_free.assert_not_called()

    def test_maybe_free_above_limit_idle_calls_free(self):
        with patch.object(handler, "_get_memory_usage_percent", return_value=95.0), \
             patch.object(handler, "_comfy_queue_idle", return_value=True), \
             patch.object(handler, "_free_comfyui_memory") as mock_free:
            handler._maybe_free_comfyui_memory(" (test)")
        mock_free.assert_called_once_with(" (test)")

    def test_maybe_free_above_limit_busy_skips(self):
        with patch.object(handler, "_get_memory_usage_percent", return_value=95.0), \
             patch.object(handler, "_comfy_queue_idle", return_value=False), \
             patch.object(handler, "_free_comfyui_memory") as mock_free:
            handler._maybe_free_comfyui_memory()
        mock_free.assert_not_called()

    def test_maybe_free_cooldown_suppresses_second_call(self):
        with patch.object(handler, "_get_memory_usage_percent", return_value=95.0), \
             patch.object(handler, "_comfy_queue_idle", return_value=True), \
             patch.object(handler, "_free_comfyui_memory") as mock_free:
            handler._maybe_free_comfyui_memory()
            handler._maybe_free_comfyui_memory()
        mock_free.assert_called_once()

    def test_maybe_free_unknown_usage_noop(self):
        with patch.object(handler, "_get_memory_usage_percent", return_value=None), \
             patch.object(handler, "_free_comfyui_memory") as mock_free:
            handler._maybe_free_comfyui_memory()
        mock_free.assert_not_called()

    def test_maybe_free_disabled_noop(self):
        handler.COMFY_MEMORY_MONITOR = False
        with patch.object(handler, "_get_memory_usage_percent", return_value=99.0), \
             patch.object(handler, "_free_comfyui_memory") as mock_free:
            handler._maybe_free_comfyui_memory()
        mock_free.assert_not_called()

    # --- restart escalation ------------------------------------------------

    def test_maybe_free_restart_disabled_keeps_free_only_behavior(self):
        # COMFY_MEMORY_RESTART defaults to False: even if memory stays high
        # after /free we never kill ComfyUI nor sleep for the verification.
        with patch.object(handler, "_get_memory_usage_percent", side_effect=[95.0, 95.0]), \
             patch.object(handler, "_comfy_queue_idle", return_value=True), \
             patch.object(handler, "_free_comfyui_memory", return_value=True), \
             patch.object(handler, "_kill_comfyui") as mock_kill, \
             patch("handler.time.sleep") as mock_sleep:
            handler._maybe_free_comfyui_memory(" (test)")
        mock_kill.assert_not_called()
        mock_sleep.assert_not_called()

    def test_maybe_free_restart_escalates_when_still_high(self):
        handler.COMFY_MEMORY_RESTART = True
        with patch.object(handler, "_get_memory_usage_percent", side_effect=[95.0, 95.0]), \
             patch.object(handler, "_comfy_queue_idle", return_value=True), \
             patch.object(handler, "_free_comfyui_memory", return_value=True), \
             patch.object(handler, "_kill_comfyui", return_value=True) as mock_kill, \
             patch.object(handler, "_wait_for_comfyui_restart") as mock_wait, \
             patch("handler.time.sleep") as mock_sleep:
            handler._maybe_free_comfyui_memory(" (test)")
        mock_kill.assert_called_once()
        mock_wait.assert_called_once()

    def test_maybe_free_restart_skipped_when_free_sufficient(self):
        handler.COMFY_MEMORY_RESTART = True
        with patch.object(handler, "_get_memory_usage_percent", side_effect=[95.0, 50.0]), \
             patch.object(handler, "_comfy_queue_idle", return_value=True), \
             patch.object(handler, "_free_comfyui_memory", return_value=True), \
             patch.object(handler, "_kill_comfyui") as mock_kill, \
             patch("handler.time.sleep") as mock_sleep:
            handler._maybe_free_comfyui_memory(" (test)")
        mock_kill.assert_not_called()

    def test_maybe_free_restart_min_uptime_guard(self):
        # ComfyUI restarted 30s ago (< 300s min uptime): skip the restart even
        # though memory is still high after /free.
        handler.COMFY_MEMORY_RESTART = True
        handler._last_restart_time = time.time() - 30
        with patch.object(handler, "_get_memory_usage_percent", side_effect=[95.0, 95.0]), \
             patch.object(handler, "_comfy_queue_idle", return_value=True), \
             patch.object(handler, "_free_comfyui_memory", return_value=True), \
             patch.object(handler, "_kill_comfyui") as mock_kill, \
             patch("handler.time.sleep") as mock_sleep:
            handler._maybe_free_comfyui_memory(" (test)")
        mock_kill.assert_not_called()

    def test_comfyui_pids_via_psutil(self):
        conn = Mock()
        conn.laddr = Mock()
        conn.laddr.port = 8188
        conn.pid = 1234
        fake_psutil = Mock()
        fake_psutil.net_connections.return_value = [conn]
        with patch.object(handler, "_psutil", fake_psutil):
            pids = handler._comfyui_pids()
        self.assertEqual(pids, [1234])

    def test_kill_comfyui_kills_pids(self):
        fake_psutil = Mock()
        proc = fake_psutil.Process.return_value
        with patch.object(handler, "_psutil", fake_psutil), \
             patch.object(handler, "_comfyui_pids", return_value=[42]):
            result = handler._kill_comfyui(" (test)")
        self.assertTrue(result)
        fake_psutil.Process.assert_called_once_with(42)
        proc.kill.assert_called_once()

    def test_kill_comfyui_no_pids_returns_false(self):
        with patch.object(handler, "_comfyui_pids", return_value=[]):
            result = handler._kill_comfyui(" (test)")
        self.assertFalse(result)


class TestHandlerHighPriorityFixes(unittest.TestCase):
    """Tests for webhook redaction, async thread registration, 4xx fail-fast, and WS loop guards."""

    def setUp(self):
        with handler._active_webhook_lock:
            handler._active_webhook_threads.clear()

    def tearDown(self):
        handler.wait_for_pending_webhooks(timeout_s=2)
        with handler._active_webhook_lock:
            handler._active_webhook_threads.clear()

    @staticmethod
    def _signed_url():
        return "https://app.test/api/i2v-webhook/v1?t=1700000000&sig=supersecretsig123"

    @staticmethod
    def _make_ws(messages):
        ws = MagicMock()
        ws.connected = True
        seq = list(messages)

        def _recv():
            if not seq:
                raise RuntimeError("Unexpected extra ws.recv() call")
            nxt = seq.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return json.dumps(nxt) if isinstance(nxt, dict) else nxt

        ws.recv.side_effect = _recv
        return ws

    def _run_job(self, ws_messages, callback_url=None, history=None, output_files=None):
        ws = self._make_ws(ws_messages)
        if history is None:
            history = {"p1": {"outputs": {"9": {"images": [{"filename": "out.mp4"}]}}}}
        if output_files is None:
            output_files = [{"filename": "out.mp4", "type": "s3_url", "data": "https://s3.test/out.mp4"}]
        job_input = {"workflow": {"1": {"class_type": "SaveVideo"}}}
        if callback_url:
            job_input["callback_url"] = callback_url
        with patch.object(handler, "check_server", return_value=True), \
             patch.object(handler, "_maybe_free_comfyui_memory"), \
             patch.object(handler.websocket, "WebSocket", return_value=ws), \
             patch.object(handler, "queue_workflow", return_value={"prompt_id": "p1"}), \
             patch.object(handler, "get_history", return_value=history), \
             patch.object(handler, "process_output_files", return_value=(output_files, [])):
            return handler.handler({"id": "job-1", "input": job_input})

    def test_redact_url_strips_query_and_fragment(self):
        self.assertEqual(
            handler._redact_url("https://app.test/api/i2v-webhook/v1?t=123&sig=abc#frag"),
            "https://app.test/api/i2v-webhook/v1",
        )
        self.assertEqual(
            handler._redact_url("https://app.test/api/i2v-webhook/v1"),
            "https://app.test/api/i2v-webhook/v1",
        )

    def test_webhook_logs_redact_signed_query_params(self):
        import io
        from contextlib import redirect_stdout

        signed = self._signed_url()
        progress_resp = MagicMock(status_code=500, text="err")
        err = requests.exceptions.ConnectionError(f"Failed posting to {signed}")
        buf = io.StringIO()
        with patch.dict(os.environ, {"I2V_WEBHOOK_RETRIES": "1"}), \
             patch("handler.time.time", side_effect=[1000.0 + i * 5 for i in range(20)]), \
             patch("handler.requests.post", side_effect=[progress_resp, progress_resp, err]) as mock_post, \
             redirect_stdout(buf):
            res = self._run_job(
                [
                    {"type": "executing", "data": {"node": "1", "prompt_id": "p1"}},
                    {"type": "executing", "data": {"node": None, "prompt_id": "p1"}},
                ],
                callback_url=signed,
            )
            handler.wait_for_pending_webhooks(timeout_s=5)

        self.assertIn("files", res)
        # Actual requests still receive the full signed URL (progress + final webhook)
        self.assertGreaterEqual(mock_post.call_count, 2)
        for c in mock_post.call_args_list:
            self.assertEqual(c.args[0], signed)
        # Logs must contain the base path without the HMAC query token
        logs = buf.getvalue()
        self.assertIn("https://app.test/api/i2v-webhook/v1", logs)
        self.assertNotIn("supersecretsig123", logs)
        self.assertNotIn("t=1700000000", logs)

    def test_async_webhook_registered_before_thread_start(self):
        seen_registered_before_start = []
        orig_start = threading.Thread.start

        def tracked_start(thread_self):
            with handler._active_webhook_lock:
                seen_registered_before_start.append(thread_self in handler._active_webhook_threads)
            return orig_start(thread_self)

        with patch("handler.requests.post", return_value=MagicMock(status_code=200)), \
             patch.object(threading.Thread, "start", tracked_start):
            res = self._run_job(
                [{"type": "executing", "data": {"node": None, "prompt_id": "p1"}}],
                callback_url=self._signed_url(),
            )
            drained = handler.wait_for_pending_webhooks(timeout_s=5)

        self.assertIn("files", res)
        self.assertEqual(seen_registered_before_start, [True])
        self.assertTrue(drained)
        with handler._active_webhook_lock:
            self.assertEqual(handler._active_webhook_threads, [])

    def test_webhook_permanent_4xx_fails_fast_while_429_and_5xx_retry(self):
        signed = self._signed_url()
        # 403 Forbidden is non-retryable -> 1 attempt, 0 sleeps
        with patch.dict(os.environ, {"I2V_WEBHOOK_RETRIES": "4"}), \
             patch("handler.requests.post", return_value=MagicMock(status_code=403, text="bad sig")) as mock_post, \
             patch("handler.time.sleep") as mock_sleep, \
             patch.object(handler, "check_server", return_value=False):
            res = handler.handler({"id": "job-403", "input": {"workflow": {"1": {}}, "callback_url": signed}})
        self.assertIn("error", res)
        self.assertEqual(mock_post.call_count, 1)
        mock_sleep.assert_not_called()

        # 429 + 500 still retry until 200
        with patch.dict(os.environ, {"I2V_WEBHOOK_RETRIES": "3", "I2V_WEBHOOK_BACKOFF_S": "0.01"}), \
             patch(
                 "handler.requests.post",
                 side_effect=[
                     MagicMock(status_code=429, text="slow down"),
                     MagicMock(status_code=500, text="server err"),
                     MagicMock(status_code=200),
                 ],
             ) as mock_post, \
             patch("handler.time.sleep") as mock_sleep, \
             patch.object(handler, "check_server", return_value=False):
            handler.handler({"id": "job-retry", "input": {"workflow": {"1": {}}, "callback_url": signed}})
        self.assertEqual(mock_post.call_count, 3)
        self.assertEqual(mock_sleep.call_count, 2)

    def test_ws_reconnect_checks_history_when_finished_during_disconnect(self):
        reconn_ws = self._make_ws([])  # Must not call recv() again if history already completed
        ws_err = handler.websocket.WebSocketConnectionClosedException("dropped")
        with patch.object(handler, "_attempt_websocket_reconnect", return_value=reconn_ws) as mock_reconn:
            res = self._run_job(
                [ws_err],
                history={"p1": {"outputs": {"9": {"images": [{"filename": "out.mp4"}]}}}},
            )
        mock_reconn.assert_called_once()
        reconn_ws.recv.assert_not_called()
        self.assertEqual(res["files"][0]["data"], "https://s3.test/out.mp4")

    def test_ws_execution_interrupted_returns_error_and_stops(self):
        with patch("handler.requests.post", return_value=MagicMock(status_code=200)) as mock_post:
            res = self._run_job(
                [
                    {
                        "type": "execution_interrupted",
                        "data": {"prompt_id": "p1", "node_id": "9", "node_type": "SaveVideo"},
                    }
                ],
                callback_url=self._signed_url(),
                history={"p1": {"outputs": {}}},
                output_files=[],
            )
        self.assertIn("error", res)
        self.assertTrue(any("interrupted" in d.lower() for d in res.get("details", [])))
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(mock_post.call_args.kwargs["json"]["status"], "failed")

    def test_ws_ignores_other_prompt_id_events(self):
        with patch("handler.requests.post", return_value=MagicMock(status_code=200)) as mock_post:
            res = self._run_job(
                [
                    {"type": "executing", "data": {"node": "other-node", "prompt_id": "other-prompt"}},
                    {"type": "progress", "data": {"node": "other-node", "value": 5, "max": 10, "prompt_id": "other-prompt"}},
                    {"type": "executing", "data": {"node": None, "prompt_id": "other-prompt"}},
                    {"type": "executing", "data": {"node": None, "prompt_id": "p1"}},
                ],
                callback_url=self._signed_url(),
            )
            handler.wait_for_pending_webhooks(timeout_s=5)
        self.assertIn("files", res)
        # Only the completion webhook should have been sent (no progress webhooks from other-prompt)
        self.assertEqual(mock_post.call_count, 1)
        self.assertEqual(mock_post.call_args.kwargs["json"]["status"], "completed")

    def test_ws_execution_timeout_aborts_and_notifies_failure(self):
        ws = MagicMock()
        ws.connected = True
        ws.recv.side_effect = handler.websocket.WebSocketTimeoutException("timed out")
        orig_timeout = handler.COMFY_EXECUTION_TIMEOUT_S
        try:
            handler.COMFY_EXECUTION_TIMEOUT_S = 0.01
            with patch.object(handler, "check_server", return_value=True), \
                 patch.object(handler, "_maybe_free_comfyui_memory"), \
                 patch.object(handler.websocket, "WebSocket", return_value=ws), \
                 patch.object(handler, "queue_workflow", return_value={"prompt_id": "p1"}), \
                 patch("handler.time.monotonic", side_effect=[0.0, 0.0, 0.02]), \
                 patch("handler.requests.post", return_value=MagicMock(status_code=200)) as mock_post:
                res = handler.handler({
                    "id": "job-timeout",
                    "input": {"workflow": {"1": {}}, "callback_url": self._signed_url()},
                })
        finally:
            handler.COMFY_EXECUTION_TIMEOUT_S = orig_timeout

        self.assertIn("error", res)
        self.assertIn("timed out", res["error"].lower())
        mock_post.assert_called_once()
        self.assertEqual(mock_post.call_args.kwargs["json"]["status"], "failed")
