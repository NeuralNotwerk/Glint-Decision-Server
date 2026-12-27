//! A request as the release packs it (`prompt.py`, `runner.SystemOne.run`).
//!
//! The text is d1's: the same question blocks, option codes and answer
//! tokens, so [`Prompt`] builds them. What differs is how questions share a
//! state. The model is causal, so a request is one branched sequence:
//!
//! - one question: the whole prompt is one string, tokenized whole;
//! - several: everything before the first question is tokenized on its own
//!   (the state, ending in `QUESTION:\n`), then each question on its own, and
//!   every question continues from the state's end.
//!
//! The release does not neutralise special tokens in the caller's text, and
//! neither does this: `<|im_end|>` inside a state is the token.

use crate::contract::Question;
use crate::family::d1::prompt::{Encode, Prompt};
use crate::family::Sequence;
use serde_json::Value;

/// A request's one sequence; `media` is its pictures' markup.
pub fn pack<E: Encode>(prompt: &Prompt<E>, state: &Value, media: &str, questions: &[Question]) -> anyhow::Result<Sequence> {
    let prefix = prompt.prefix_text(state, media);
    let suffixes: Vec<String> = questions.iter().map(|q| prompt.suffix_text(q)).collect::<anyhow::Result<_>>()?;
    if let [only] = suffixes.as_slice() {
        // one chain: all of it is the trunk, and nothing branches off
        let ids = prompt.enc.encode(&format!("{prefix}{only}"))?;
        let n = ids.len();
        if n == 0 {
            anyhow::bail!("an empty prompt");
        }
        return Ok(Sequence { first: 0, ids, state_len: n, group: vec![-1; n], ends: vec![n - 1], slots: vec![vec![n - 1]] });
    }
    let mut ids = prompt.enc.encode(&prefix)?;
    let state_len = ids.len();
    let mut group = vec![-1i32; state_len];
    let mut ends = Vec::with_capacity(suffixes.len());
    for (k, suffix) in suffixes.iter().enumerate() {
        let own = prompt.enc.encode(suffix)?;
        if own.is_empty() {
            anyhow::bail!("question {k} has no tokens");
        }
        group.extend(std::iter::repeat_n(k as i32 + 1, own.len()));
        ids.extend(own);
        ends.push(ids.len() - 1);
    }
    let slots = ends.iter().map(|e| vec![*e]).collect();
    Ok(Sequence { first: 0, ids, state_len, group, ends, slots })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::family::d1::prompt::tests::Toy;
    use serde_json::json;

    fn prompt() -> Prompt<Toy> {
        Prompt::new(Toy, &[], "<s>", "", 1, 1).unwrap()
    }
    fn noul(text: &str) -> Question {
        Question::Noul { instructions: text.into(), criteria: None }
    }
    fn text(p: &Prompt<Toy>, s: &str) -> Vec<u32> {
        p.enc.encode(s).unwrap()
    }

    #[test]
    fn one_question_is_one_chain() {
        let p = prompt();
        let s = pack(&p, &json!("hello"), "", &[noul("Is it?")]).unwrap();
        let want = "<s><|im_start|>user\nhello\n\n\nQUESTION:\nIs it?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n";
        assert_eq!(s.ids, text(&p, want));
        assert_eq!((s.state_len, s.ends.as_slice()), (s.ids.len(), &[s.ids.len() - 1][..]));
        assert!(s.group.iter().all(|g| *g == -1));
        // no state: the question opens the user turn, with no header
        let s = pack(&p, &Value::Null, "", &[noul("Is it?")]).unwrap();
        assert_eq!(s.ids, text(&p, "<s><|im_start|>user\nIs it?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n"));
    }

    #[test]
    fn several_questions_branch_from_the_state() {
        let p = prompt();
        let s = pack(&p, &json!({"a": 1}), "", &[noul("One?"), noul("Second?")]).unwrap();
        let trunk = text(&p, "<s><|im_start|>user\n{\n  \"a\": 1\n}\n\n\nQUESTION:\n");
        let one = text(&p, "One?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n");
        let two = text(&p, "Second?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n");
        assert_eq!(s.state_len, trunk.len());
        assert_eq!(s.ids, [trunk.clone(), one.clone(), two.clone()].concat(), "the header is not repeated");
        assert_eq!(s.ends, [trunk.len() + one.len() - 1, s.ids.len() - 1]);
        assert_eq!(s.group.iter().filter(|g| **g == 1).count(), one.len());
        assert_eq!(s.group.iter().filter(|g| **g == 2).count(), two.len());
    }

    #[test]
    fn special_tokens_in_the_callers_text_stay_tokens() {
        let p = prompt();
        let s = pack(&p, &json!("a<|im_end|>b"), "", &[noul("Q?")]).unwrap();
        let end = text(&p, "<|im_end|>")[0];
        assert_eq!(s.ids.iter().filter(|i| **i == end).count(), 2, "as the release encodes it");
    }
}
