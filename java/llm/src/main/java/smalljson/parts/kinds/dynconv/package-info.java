/**
 * The dynamic convolution kind ("dynconv"): after some linear layers, each token mixes in the tokens just before it,
 * with weights it makes for itself (Sieberling, Runwal, Panda, Kim, NeurIPS 2026). The Python version is
 * smalljson/parts/kinds/dynconv/model.py; this one follows it line by line.
 */
package smalljson.parts.kinds.dynconv;
