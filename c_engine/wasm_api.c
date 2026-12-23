#include "calcseek_engine.h"
#include <stdint.h>
#include <stdlib.h>
static CalcSeekState state;
static float *kda_buf;
static uint32_t *kv_buf;
static int initialized=0;
int wasm_init(int max_seq,uint32_t seed){if(max_seq<16)max_seq=16;if(max_seq>CS_MAX_SEQ)max_seq=CS_MAX_SEQ;if(!kda_buf)kda_buf=(float*)calloc(6u*CS_N_Q_HEADS*CS_D_HEAD*CS_D_HEAD,sizeof(float));if(!kv_buf)kv_buf=(uint32_t*)calloc((size_t)max_seq*2u*CS_N_KV_HEADS*CS_D_HEAD,sizeof(uint32_t));if(!kda_buf||!kv_buf)return 0;cs_init(&state,kda_buf,kv_buf,max_seq,seed);initialized=1;return 1;}
void wasm_reset(uint32_t seed){if(initialized)cs_reset(&state,seed);}
void wasm_step(int id){if(initialized)cs_step(&state,id);}
int wasm_sample(float temperature,float top_p,float rep_penalty){return initialized?cs_sample(&state,0,0,temperature,top_p,rep_penalty):-1;}
int wasm_argmax(void){return initialized?cs_argmax(&state):-1;}
int wasm_position(void){return initialized?state.pos:0;}
int wasm_encode(const char *s,int *ids,int cap){return cs_bpe_encode(s,ids,cap);}
int wasm_token_string(int id,char *out,int cap){return cs_tok_str(id,out,cap);}
