# 개발과 백업 이력 관리

`main`은 기본 저장소 안내, `feat/ai-integration`은 성능 개선 전 이미지 AI 구현 백업이다. 첫 구현 스냅샷을 이후 개선 실험의 비교 기준으로 보존한다. 합의한 브랜치 형식을 유지하며 다음 개선은 `feat/model-improvement` 등 별도 브랜치에서 실제 변경 단위로 커밋할 수 있다.

```powershell
git fetch origin
git switch feat/ai-integration
git pull --ff-only
git switch -c feat/model-improvement
# 코드 수정·검증 후 실제 수정 파일만 추가.
git add <수정파일경로>
git diff --cached
git commit -m "feat: 일반 도로 사진 탐지 개선"
git push -u origin feat/model-improvement
```

이미 해당 개선 브랜치에서 작업 중이면 새로 만들지 않고 추가 커밋한다. 모델 교체 전후에는 동일한 고정 평가셋과 일반 촬영 사진 평가를 구분해 기록한다. 검증에 반복 사용한 실패 사진만으로 성능이 개선됐다고 결론 내리지 않는다. 실험마다 데이터 버전·학습 설정·평가 지표·가중치 SHA-256을 기록하며, 원본 데이터와 가중치를 Git에 추가하지 않는다.

별도 담당자의 데이터 확보·전처리 코드는 현재 백업에서 제외했다. 이후 그 담당자가 직접 검증·보완해 자신의 실제 작업으로 커밋하고 PR로 합친다. 커밋 작성자와 작업 내용은 실제 수행에 맞춘다.
