# Kuma converter

Kumaのソースを、読めるGNU C++23のソースへ変換するための独立版です。

この変換器とREADMEは、生成AI（OpenAI Codex等）を使用して作成・編集しています。生成結果の正しさや競技規約への適合を保証するものではありません。変換器は決められた構文規則で動作し、AIや外部APIを呼び出しません。提出、自動ログイン、問題取得、採点待ち、エディタ連携は含みません。

## 内容

`convert.py`が入口で、`kuma/`には構文解析・C++出力とその補助モジュールがあります。単一ファイルへ圧縮せず、変換処理を読める形で残しています。Pythonの標準ライブラリだけを使います。

元の開発用リポジトリやGit履歴、コンテストの解答、認証情報、端末設定は含めていません。生成C++のコンパイルに必要なヘッダは別途用意します。

## 練習用の入力コードを生成する

`kuma_input.py` は、終了済みのABC・ARC・AGCの公式ページを受け取り、純Kuma v2で入力を読むコードを作ります。対象は入力形式と制約から型と個数が分かる部分だけです。入力例は読み取り方の照合に使います。問題の取得、保存、解法の生成、提出は行いません。生成時にAIや外部サービスは使いません。

次の関数には、公式の個別問題ページのHTML、コンテストID、問題ID、公式入力例の文字列のリストを渡します。`revision` にはこのファイルを取得した公開コミットの40桁のSHAを指定します。

```python
from kuma_input import practice

def input_preview(html, contest, task, examples, revision):
    plan = practice(html, contest, task, examples)
    if plan.reason:
        print(plan.reason)
    for row in plan.reads:
        print(row.describe())
    return plan.referenced_code(revision)
```

`plan.status` は全体を読めると `full`、先頭までなら `prefix`、見送ると `none` です。`plan.automatic` が偽のときは、自動挿入を避けてください。巨大な整数や十進小数を文字列として保つ候補も確認が必要です。ケースやクエリごとに読み直す変数はループ内で使います。

[AtCoder生成AI対策ルール（20261014版）](https://info.atcoder.jp/entry/llm-rules-ja) にはルールベースの入出力コード生成が許容例として挙げられています。このモジュールは練習用です。公開時期や参照URLに関する条件も各大会の規則で確認してください。

## v2 で変換する

Python 3.10 以降を使います。[公開ヘッダ](https://github.com/facedolid/atcoder-headers/tree/8de134a1a846affad8838b07db94d087a733cb90) と [AtCoder Library](https://github.com/atcoder/ac-library/tree/864245a00b00dd008d1abfdc239618fdb7d139da) の指定版を展開してから、両方のパスを渡します。変換器が内容を照合し、必要なコードを選んで出力します。

```sh
python3 convert.py example.kuma --headers atcoder-headers/include --acl ac-library -o example.cpp
g++ -std=gnu++23 -O2 example.cpp -o example
```

Kuma の式と標準 C++ の型や関数を同じファイルに書けます。たとえば `#include <algorithm>` を先頭に書くと、Kuma の配列 `a` に `std::sort(a.begin(), a.end())` を使えます。例外処理は `try`、`catch`、`finally` をインデントして書きます。手元で `trace` を標準エラーに出すときはコンパイル時に `-DLOCAL` を付けます。

v2 はモードの指定が不要です。変換に失敗したときも別の解釈に切り替えません。出力は変換した C++ 本体です。提出する場合は大会規約に従い、原文と使用したライブラリや変換器の出典を別途記載してください。

## 従来の引数で変換する

Python 3.10以降が必要です。次の内容を`example.kuma`として保存します。

```text
n := input
print n + 1
```

このフォルダで実行します。

```sh
python3 convert.py example.kuma -o example.cpp
```

出力先が既にある場合は上書きせず終了します。別の出力名を指定してください。変換時に入力プログラムを実行することはありません。

コマンドでモードを省略すると、先頭行のモード指定に従います。先頭行にも指定がなければ、構文から純Kumaと混在Kumaを判定します。この既定経路では、C++の構文チェックによる無変換判定は行いません。混在として扱う場合は `--mode mixed` を指定できます。

`--mode cpp`は無変換です。`--mode auto`はローカルのC++コンパイラによる構文チェックが成功した場合だけ無変換にし、それ以外をKumaとして変換します。構文チェックには5秒の上限があり、コンパイラが使えない場合や時間切れの場合は終了します。コンパイラは`CXX`で指定できます。構文チェックではソース中のinclude先を読みます。

`--compile-commands PATH`で構文チェック用の設定を明示できます。指定がない場合でも`KUMA_COMPILE_COMMANDS`環境変数があれば使用します。通常の変換にコンパイルデータベースは不要です。

## 生成C++をコンパイルする

変換結果は`kuma.hpp`を参照します。このヘッダは`ac.hpp`と`ac_io.hpp`に依存します。変換器の配布物にこれらは含めていません。

公開ヘッダは[atcoder-headers](https://github.com/facedolid/atcoder-headers)で管理されています。互換性のある同一版の`kuma.hpp`、`ac.hpp`、`ac_io.hpp`を別の`headers/`フォルダへ置きます。入力ソースが別のライブラリをincludeしていれば、その依存も必要です。ヘッダの取得や更新を変換器が自動で行うことはありません。

GNU C++23対応のGCCを使う場合の例です。`g++`は実際にインストールしたGCCの名前に読み替えます。

```sh
g++ -std=c++23 -O2 -DAC_NO_ACL -Iheaders example.cpp -o example
printf '4\n' | ./example
```

この例の出力は`5`です。`AC_NO_ACL`はAtCoder Libraryを使わない例向けの指定です。ACLを使うソースでは指定を外し、ACLも用意します。macOSの標準`g++`はApple Clangであるため、GNU GCCとは区別してください。

### AtCoder Libraryを使う例

純Kumaでは、固定法の `mint998244353`・`mint1000000007`、`convolution998`・`convolution_ll`、`two_sat`、バイト単位の `suffix_array_bytes`・`z_algorithm_bytes`・`lcp_array_bytes` を使えます。整数の逆元を求める `inv_mod(x, m)` は正の法と互いに素な整数を受け取り、ACLなしでも使えます。

次を `acl-example.kuma` として保存します。

```text
print convolution_ll([-1, 2], [3, 4])
print mint1000000007(2).inv().val()
```

`acl/` の直下にACLの `atcoder/` ディレクトリを置き、対応する公開ヘッダを `headers/` に用意します。

```sh
python3 convert.py acl-example.kuma -o acl-example.cpp
g++ -std=c++23 -O2 -Iheaders -Iacl acl-example.cpp -o acl-example
./acl-example
```

出力は `-3 2 8`、次の行に `500000004` です。`convolution_ll` の出力は最大 `2^24` 要素です。係数の絶対値が `i64` の最大値以下と確認できない入力は、実際には収まる場合も含めてエラーになります。`lcp_array_bytes` の第2引数には同じ文字列の接尾辞配列を渡します。2-SATの `answer()` は、節を追加した後に判定が `true` になってから呼びます。

## 元のソースと出力

Kumaを変換した場合は、元のソース全文とSHA-256を生成C++の先頭コメントに残します。ファイル名は末尾の名前だけを記録し、変換器から絶対パスや`#line`を追加しません。元のソース自体にパスや秘密情報があれば、コメントにも残るため、共有前に入力内容を確認してください。

無変換のC++にはコメントを付け足しません。`__LINE__`などの意味を変えないためです。使った機能に必要な実行時処理が出力に含まれるので、ソースと同じ長さになるとは限りません。名前を難読化する処理は追加していません。

## ライセンスと競技での利用

このリポジトリには利用許諾のLICENSEを設定していません。公開・再配布の前に、変換器と実行時ヘッダの権利およびライセンスを確認し、適切な表示を用意してください。

競技での利用を公式に認定されたものではありません。公開時点、参照URL、生成AIの利用、提出コードの要件は、参加するコンテストの最新ルールに従います。元のソースをコメントに残すことだけで、規約への適合が保証されるわけではありません。

## 対応範囲

try/catchと初回代入による自動宣言に対応しています。C++混在コードでの初回代入はC++コンパイラによる名前確認が必要で、最大15秒で終了します。ヘッダ不足や判定が難しい場合には明示宣言`:=`を使います。名前確認用ヘッダはこのフォルダの`include/`へ置くか、`--compile-commands`で指定します。独立版の入口とコンパイラ検出用の依存配置は、開発用CLIから切り離しています。

C++混在のmainでは、セミコロンのない単独名が未宣言だとコンパイラで確認できれば、`i64`の0で宣言します。`struct`を定義したファイルでも使えます。ヘッダがない場合や、ソースにクラス・テンプレート・マクロ定義や条件付き指令があるなど名前を確認できない場合は、`ans := 0`のように明示してください。既存のC++名とセミコロン付き式文はそのまま扱います。

混在C++で宣言済みの `std::vector<T>` に `a = input(n)` と代入するときは、C++の構文検査が全体で成功した場合に要素型 `T` を使います。構造体・マクロ定義などを含む場合や、ほかのエラーで確認できない場合は、`a = input<string>(n)` のように要素型を明示してください。
