# AI 이미지 생성

`request.json`을 수정해 `ai-image` 브랜치에 올리면 GitHub Actions가 이미지를 만들어 `images/`에 저장합니다.

- `prompt`: 영어로 작성
- `width`, `height`: 64의 배수 (예: 세로 896x1152, 정사각 1024x1024)
- `seed`: 숫자를 바꾸면 다른 그림이 나옵니다

공개 저장소이므로 요청 문구와 결과 이미지는 누구나 볼 수 있습니다.
사용 모델: SDXL Base 1.0, SDXL-Lightning (openrail++)
