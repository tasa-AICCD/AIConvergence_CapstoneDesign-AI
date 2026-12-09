"""업로드 제한·사진 회전·API 전달·프론트 CORS 연결 검사."""
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from traffic_data.detection import read_photo
from traffic_data.api import app, create_app


class PhotoUploadTests(unittest.TestCase):
    def test_invalid_photo_rejected(self):
        with self.assertRaises(HTTPException) as error:
            read_photo(b'not an image')
        self.assertEqual(error.exception.status_code, 422)

    def test_decoder_survives_global_model_library_patch(self):
        with patch('traffic_data.detection.Image.open', side_effect=RuntimeError('global patch')):
            with self.assertRaises(HTTPException) as error:
                read_photo(b'invalid image')
        self.assertEqual(error.exception.status_code, 422)

    def test_exif_rotation_applied_before_inference(self):
        photo = Image.new('RGB', (30, 20))
        exif = Image.Exif()
        exif[274] = 6
        content = io.BytesIO()
        photo.save(content, format='JPEG', exif=exif)
        self.assertEqual(read_photo(content.getvalue()).size, (20, 30))

    def test_pixel_limit(self):
        content = io.BytesIO()
        Image.new('RGB', (2, 2)).save(content, format='PNG')
        with patch('traffic_data.detection.MAX_PIXELS', 3):
            with self.assertRaises(HTTPException) as error:
                read_photo(content.getvalue())
        self.assertEqual(error.exception.status_code, 413)

    def test_upload_limit_and_empty_body(self):
        client = TestClient(app)
        self.assertEqual(client.post('/api/detect', content=b'').status_code, 422)
        with patch('traffic_data.photo_api.MAX_UPLOAD_BYTES', 8):
            self.assertEqual(client.post('/api/detect', content=b'123456789').status_code, 413)

    def test_binary_upload_and_location(self):
        with patch('traffic_data.photo_api.detect_photo', return_value={'detections': []}) as detect:
            response = TestClient(app).post('/api/detect', params={'location': '  테스트 도로  '}, content=b'photo bytes')
        self.assertEqual(response.status_code, 200)
        detect.assert_called_once_with(b'photo bytes', '테스트 도로')

    def test_frontend_preflight(self):
        client = TestClient(create_app(['http://localhost:5173']))
        headers = {'Origin': 'http://localhost:5173', 'Access-Control-Request-Method': 'POST',
                   'Access-Control-Request-Headers': 'content-type'}
        response = client.options('/api/detect', headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers['access-control-allow-origin'], 'http://localhost:5173')
        headers['Origin'] = 'http://localhost:9999'
        self.assertEqual(client.options('/api/detect', headers=headers).status_code, 400)


if __name__ == '__main__':
    unittest.main()
