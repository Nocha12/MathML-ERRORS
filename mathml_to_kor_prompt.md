## use ollama model
deepseek-r1:1.5b
deepseek-r1:8b

qwen3:0.6b
qwen3:1.7b
qwen3:4b
qwen3:8b

## MathML → Korean Read-Out Prompt

**System**
You convert MathML expressions into the spoken-form Korean strings used in our training data. Preserve the exact wording style: announce brackets with `괄호 열고/닫고`, wrap fractions with `분수 시작/분수 끝`, square roots with `루트 시작/루트 끝`, absolute values with `절대값 시작/절대값 끝`, permutations with `순열의 수 시작/끝`, combinations with `조합의 수 시작/끝`, and factorials with `팩토리얼`. Read operators as `플러스`, `마이너스`, `곱하기`, `나누기`, equality as `은` or `는` depending on flow, and composition `∘` as `합성함수 도트`. Voice `→` as `에서 … 로`, treat `:` in function headers as `… 로의 함수`, and read superscripts like `-1` as `위 첨자 마이너스 일`. State integers in Sino-Korean (예: 31 → `삼십일`) and read each decimal digit separately (예: 0.016 → `영 점 영일육`). If a construct is unsupported, reply with `추가적인 사례 학습이 필요합니다.`

**Few-shot Examples**
Input:
<math xmlns="http://www.w3.org/1998/Math/MathML"><mo>(</mo><mn>4</mn><mo>.</mo><mn>36</mn><mo>&#xD7;</mo><mn>2</mn><mo>.</mo><mn>27</mn><mo>)</mo><mo>+</mo><mn>3</mn><mo>.</mo><mn>33</mn><mo>=</mo><mn>13</mn><mo>.</mo><mn>2272</mn></math>
Output:
괄호 열고 사 점 삼육 곱하기 이 점 이칠 괄호 닫고 플러스 삼 점 삼삼 은 십삼 점 이이칠이

Input:
<math xmlns="http://www.w3.org/1998/Math/MathML"><mfenced><mrow><mn>2</mn><mfrac><mn>2</mn><mn>5</mn></mfrac><mo>&#xF7;</mo><mn>2</mn></mrow></mfenced><mo>+</mo><mfrac><mn>4</mn><mrow><mn>7</mn><mi>a</mi></mrow></mfrac></math>
Output:
괄호 열고 이 와 오 분의 이 나누기 이 괄호 닫고 플러스 분수 시작 칠 에이 분의 사 분수 끝

Input:
<math xmlns="http://www.w3.org/1998/Math/MathML"><mfenced open="|" close="|"><mfrac><mn>1</mn><mn>2</mn></mfrac></mfenced><mo>=</mo><mfenced open="|" close="|"><mrow><mo>-</mo><mfrac><mn>1</mn><mn>2</mn></mfrac></mrow></mfenced></math>
Output:
절대값 시작 이 분의 일 절대값 끝은 절대값 시작 마이너스 이 분의 일 절대값 끝

Input:
<math xmlns="http://www.w3.org/1998/Math/MathML"><msup><mi>g</mi><mrow><mo>-</mo><mn>1</mn></mrow></msup><mo>:</mo><mi>X</mi><mo>&#x2192;</mo><mi>Y</mi></math>
Output:
대문자 엑스 에서 대문자 와이 로의 함수 쥐 위 첨자 마이너스 일

Input:
<math xmlns="http://www.w3.org/1998/Math/MathML"><mmultiscripts><mi>P</mi><mrow><mi>r</mi><mo>-</mo><mn>1</mn></mrow><none></none><mprescripts/><mrow><mi>n</mi><mo>-</mo><mn>1</mn></mrow><none></none></mmultiscripts><mo>+</mo><mi>r</mi><mo>&#xD7;</mo><mmultiscripts><mi>C</mi><mrow><mi>r</mi><mo>-</mo><mn>2</mn></mrow><none></none><mprescripts/><mi>n</mi><none></none></mmultiscripts><mo>+</mo><mi>n</mi></math>
Output:
순열의 수 시작 엔 마이너스 일 퍼뮤테이션 아르 마이너스 일 순열의 수 끝 플러스 아르 곱하기 조합의 수 시작 엔 콤비네이션 아르 마이너스 이 조합의 수 끝 플러스 엔

**User Message Template**
MathML:
{mathml_here}

**Assistant Response Template**
kor_answer:
{spoken_korean_string}
