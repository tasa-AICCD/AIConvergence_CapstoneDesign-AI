"""업로드 제한·사진 회전·API 전달·프론트 CORS 연결 검사."""
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fastapi import HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from traffic_data.detection import read_photo
from traffic_data.detection import detect_photo
from traffic_data.api import app, create_app


class PhotoUploadTests(unittest.TestCase):
    def test_crack_label_and_basis_follow_actual_model_class(self):
        """확장 모델의 균열을 도로파임으로 오표시하지 않는 응답 계약 검사."""
        class Values:
            def __init__(self, values):
                self.values=values
            def cpu(self):
                return self
            def tolist(self):
                return self.values
        result=SimpleNamespace(names={0:'pothole',1:'longitudinal_crack',2:'transverse_crack',3:'alligator_crack'},
            boxes=SimpleNamespace(xyxy=Values([[0,0,2,2]]),conf=Values([.8]),cls=Values([2])))
        model=SimpleNamespace(predict=lambda **kwargs:[result])
        modules={'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False)),
                 'ultralytics':SimpleNamespace(YOLO=object)}
        content=io.BytesIO()
        Image.new('RGB',(4,4)).save(content,format='PNG')
        with patch.dict(sys.modules,modules),patch('traffic_data.detection._model',model),patch('traffic_data.detection.CHECKPOINT') as checkpoint:
            checkpoint.is_file.return_value=True
            response=detect_photo(content.getvalue(),'')
        self.assertEqual(response['detections'][0]['label'],'가로 균열')
        self.assertEqual(len(response['analysis_basis']['supported_types']),4)
        self.assertEqual(response['analysis_basis']['evidence'],response['detections'])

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
