"""기존 특수 촬영 사진의 검은 모서리 마스크 형태 확인 기능."""
from PIL import ImageStat


def has_capture_mask(image):
    """정방형·검은 하단 양쪽 모서리·밝은 중앙 조건의 보수적 프로파일 확인 기능."""
    width,height=image.size
    if min(width,height)<512 or not .95<=width/height<=1.05:
        return False
    gray=image.convert('L')
    corners=[(0,int(height*.8),int(width*.1),height),
             (int(width*.9),int(height*.8),width,height)]
    for rectangle in corners:
        region=gray.crop(rectangle)
        histogram=region.histogram()
        if sum(histogram[:13])/max(1,region.width*region.height)<.98:
            return False
    center=gray.crop((int(width*.4),int(height*.2),int(width*.6),int(height*.8)))
    return ImageStat.Stat(center).mean[0]>30
