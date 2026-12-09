"""일반 사진과 촬영 마스크 프로파일의 잘못된 분기 방지 검사."""
import sys
import unittest
from pathlib import Path
from PIL import Image,ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from traffic_data.photo_profile import has_capture_mask


class CaptureProfileTests(unittest.TestCase):
    def test_masked_corners_with_visible_center(self):
        image=Image.new('RGB',(512,512),'gray')
        draw=ImageDraw.Draw(image)
        draw.rectangle((0,409,51,511),fill='black')
        draw.rectangle((460,409,511,511),fill='black')
        self.assertTrue(has_capture_mask(image))

    def test_uniform_dark_or_plain_images_are_not_capture_masks(self):
        for color in ('black','gray','white'):
            self.assertFalse(has_capture_mask(Image.new('RGB',(512,512),color)))

    def test_small_and_landscape_images_keep_general_profile(self):
        self.assertFalse(has_capture_mask(Image.new('RGB',(4,4),'black')))
        self.assertFalse(has_capture_mask(Image.new('RGB',(1024,512),'black')))


if __name__=='__main__':
    unittest.main()
