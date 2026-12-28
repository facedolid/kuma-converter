# Kuma v2 Rust converter

Kuma v2の原文をGNU C++23へ変換し、標準出力に書き出します。変換は決められた規則に従ってローカルで行います。Python、外部API、提出、ログイン、問題取得、エディタ機能は使いません。

`std::`、`std::ranges::` で明示した標準名と、`atcoder::` で指定したACLの `dsu`、`modint`、`convolution` などを扱います。変換器が型と変更対象を確認できない呼び出しには `cpp<T>{...}` または `cpp { ... }` を使ってください。先頭に書けるのは対応する標準ヘッダ、固定済みのACL、同梱の `ac.hpp` と `ac_*.hpp` です。旧 `// kuma: mixed` は互換性のため受け付けます。自作ヘッダ、`cpp global`、独立したC++翻訳単位は対象外です。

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

`kuma-converter --check-mobile-source` は標準入力から64 KiBまでの原文を読みます。検査に通ると `kuma-mobile-source-v1` と改行を出力します。C++の出力、コンパイル、実行、提出の承認は行いません。

Mobileでは `cpp { std::ranges::sort(@a); }` や `cpp<i64>{std::accumulate(@a.begin(), @a.end(), 0LL)}` のように、対応する競プロ向けの名前を使えます。Kumaの変数はブロック内で `@a`、直接呼び出す式では `a` と書きます。ヘッダ指定、混在指定、マクロ、`using`、ファイルや通信、外部プロセスの操作は使えません。ホスト側の認証と実行隔離は別途必要です。

## 依存関係

Rustの依存はCargo.lockに記録しています。依存パッケージのソースとビルド済み実行ファイルは同梱しません。Unicode文字データの利用条件は同梱のUNICODE-LICENSE.txtを参照してください。AtCoder Libraryには同ライブラリのCC0 1.0が適用されます。
