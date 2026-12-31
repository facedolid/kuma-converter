# Kuma v2 Rust converter

Kuma v2の原文をGNU C++23へ変換し、標準出力に書き出します。変換は決められた規則に従ってローカルで行います。Python、外部API、提出、ログイン、問題取得、エディタ機能は使いません。

Kumaの文と並べて、`std::vector`、`std::cout`、`atcoder::dsu` などを使えます。1行に1文ずつ書く場合、`main` と行末のセミコロンは不要です。C++の式や文の範囲を明示するときは `cpp<T>{...}` や `cpp { ... }` を使います。通常の変換では、検査に通る型や関数の定義を `cpp global { ... }` にも書けます。

独立したC++プログラムには、使うヘッダと `main` を書き、C++の文末にセミコロンを付けます。変換器は元のC++の初期化や名前解決を保ち、Kuma用の `main` を追加しません。混在を明示する `// kuma: mixed` にも対応します。Kumaの文と組み合わせる場合、先頭で指定できるのは対応する標準ヘッダ、固定したACL、同梱の `ac.hpp` や `ac_*.hpp` です。自作ヘッダは読み込みません。

この変換器と文書の作成・編集には生成AI（OpenAI Codex等）を使用しました。変換結果の正しさや競技規約への適合は保証しません。

## 使い方

Rust 2024 edition に対応するツールチェーンで、この公開コミットを変更せずにビルドします。対応する [ヘッダ](https://github.com/facedolid/atcoder-headers) はこの変換器と同名のリリースブランチから、[AtCoder Library](https://github.com/atcoder/ac-library/tree/864245a00b00dd008d1abfdc239618fdb7d139da) はリンク先のコミットから別々に用意します。例では両方が隣のディレクトリにあります。

```sh
cargo build --release --locked
headers=$(git -C ../atcoder-headers rev-parse HEAD)
converter=$(git rev-parse HEAD)
./target/release/kuma-converter example.kuma ../atcoder-headers/include ../ac-library "$headers" "$converter" > example.cpp
```

引数のSHAは出典表示用です。実際に入手した両公開コミットの40桁のSHAを使ってください。変換器は形式とヘッダ・ACLの内容を検査します。オンラインの公開照合や署名の検証は行いません。生成物には原文と出典が入り、上限は524,288バイトです。`--local` を末尾に追加すると、ローカル実行向けに行指令のファイル名を残します。

## Mobile用の入力検査

`kuma-converter --check-mobile-source` は標準入力から64 KiBまでの原文を読みます。合格時の出力は `kuma-mobile-source-v1` と改行です。C++の出力、コンパイル、実行、提出の承認は行いません。

MobileでKumaとC++を組み合わせる規則は通常の変換と同じです。例えば `auto [x,y] = std::make_pair(1,"ab")` の次の行に `println y.size()` と書くと、`2` と改行を出力します。Kumaの配列 `a` を並べ替えるときは `std::ranges::sort(a)` と書けます。明示したC++ブロックの中でKumaの変数を参照するときは `@` が必要です。配列の整列は `cpp { std::ranges::sort(@a); }`、要素の和を受け取る式は `cpp<i64>{std::accumulate(@a.begin(), @a.end(), 0LL)}` と書きます。

Mobileの入力検査では、標準入出力、コンテナ、アルゴリズム、ACLなど、確認できる名前とヘッダに限ります。独立したC++プログラムでは、対応するヘッダの後に `using namespace std;` を置けます。引数のない `int main()` または `signed main()` の中に処理を書きます。マクロ、`cpp global`、外部ファイル、通信、別プロセスやスレッドの起動は使えません。

この検査だけでは安全に実行できません。ホスト側で利用者を認証し、コンパイルと実行をそれぞれ隔離して、通信、ファイル、プロセスと資源の利用を制限してください。

## 依存関係

Rustの依存はCargo.lockに記録しています。依存パッケージのソースとビルド済み実行ファイルは同梱しません。Unicode文字データの利用条件は同梱のUNICODE-LICENSE.txtを参照してください。AtCoder Libraryには同ライブラリのCC0 1.0が適用されます。
