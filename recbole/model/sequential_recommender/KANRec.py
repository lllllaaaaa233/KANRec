import torch
from torch import nn
from functools import partial
from recbole.model.abstract_recommender import SequentialRecommender
from recbole.model.layers import  FeatureSeqEmbLayer
from recbole.model.loss import BPRLoss
from recbole.model.kanlayer import KAN
from recbole.model.ckan import CKANEncoder
import torch.nn.functional as F

    
class SKAN(nn.Module):
    def __init__(self, in_shape, n_layers, expansion_factor = 2, dropout=0.):
        super().__init__()

        self.c = KAN([in_shape[0], in_shape[0]], n_layers=n_layers)
        self.h = KAN([in_shape[1], in_shape[1]], n_layers=n_layers)
        self.norm2 = nn.LayerNorm(in_shape[1])
    def forward(self, x, A=False):
        xn = self.norm2(x)
        x0 = (self.c(xn.transpose(1,2).contiguous())).transpose(2,1).contiguous()
        x0 = self.norm2(x0)
        x1 = self.h(xn)
        x1 = self.norm2(x1)
        y = x0 + x1
        y += x 
        y = self.norm2(y)
        return y

class KANRec(SequentialRecommender):

    def __init__(self, config, dataset, seq_len = 50):
        super(KANRec, self).__init__(config, dataset)

        # load parameters info
        self.n_layers = config['n_layers']
        self.n_heads = config['n_heads']
        self.hidden_size = config['hidden_size']  # same as embedding_size
        self.hidden_dropout_prob = config['hidden_dropout_prob']
        self.hidden_act = config['hidden_act']
        self.layer_norm_eps = config['layer_norm_eps']
        self.selected_features = config['selected_features']
        self.pooling_mode = config['pooling_mode']
        self.device = config['device']
        expansion_factor = 2
        layers = 2
        self.num_feature_field = len(config['selected_features'])
        self.layerSize = self.num_feature_field + 1

        self.initializer_range = config['initializer_range']
        self.loss_type = config['loss_type']

        # define layers and loss
        self.item_embedding = nn.Embedding(self.n_items, self.hidden_size, padding_idx=0)

        self.feature_embed_layer = FeatureSeqEmbLayer(
            dataset, self.hidden_size, self.selected_features, self.pooling_mode, self.device
        )

        self.layers = nn.ModuleList([])
        self.dim_new = self.num_feature_field + 1
        self.layers.append(SKAN([seq_len, self.hidden_size], layers, expansion_factor, self.hidden_dropout_prob))
        self.layers.append(CKANEncoder(
            self.hidden_size,
            ckan_type=1,
            hidden_dropout_prob=0.5,
            kernel=3,
            attn_dim=0,  
            causal=False  
        ))
        self.kan_layer_1 = KAN([self.hidden_size * (self.num_feature_field + 1), self.hidden_size], n_layers=1)
        self.LayerNorm = nn.LayerNorm(self.hidden_size, eps=self.layer_norm_eps)
        self.layer_norm = nn.LayerNorm(self.dim_new*self.hidden_size)
        
        if self.loss_type == 'BPR':
            self.loss_fct = BPRLoss()
        elif self.loss_type == 'CE':
            self.loss_fct = nn.CrossEntropyLoss()
        else:
            raise NotImplementedError("Make sure 'loss_type' in ['BPR', 'CE']!")
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """ Initialize the weights """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    def forward(self, item_seq, item_seq_len):
        item_emb = self.item_embedding(item_seq)
        
        sparse_embedding, dense_embedding = self.feature_embed_layer(None, item_seq)
        sparse_embedding = sparse_embedding['item']
        dense_embedding = dense_embedding['item']
        if sparse_embedding is not None:
            feature_embeddings = sparse_embedding
        if dense_embedding is not None:
            if sparse_embedding is not None:
                feature_embeddings = torch.cat((sparse_embedding,dense_embedding),2)
            else:
                feature_embeddings = dense_embedding
        item_emb = torch.unsqueeze(item_emb,2)
        item_emb = torch.cat((item_emb,feature_embeddings),2)

        batch , ite_seq , _ , _ = item_emb.shape
        item_emb = item_emb.reshape(batch, ite_seq, self.dim_new*self.hidden_size )
    
        item_emb = self.layer_norm(item_emb)
        mixer_outputs = self.kan_layer_1(item_emb) 
            
        outputs = self.layers[0](mixer_outputs)
        outputs_1 = self.layers[1](mixer_outputs)
        outputs_ = outputs+outputs_1

        output = torch.mean(outputs_, dim=1)
        output = self.LayerNorm(output)
        return output

    def calculate_loss(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        pos_items = interaction[self.POS_ITEM_ID]
        if self.loss_type == 'BPR':
            neg_items = interaction[self.NEG_ITEM_ID]
            pos_items_emb = self.item_embedding(pos_items)
            neg_items_emb = self.item_embedding(neg_items)
            pos_score = torch.sum(seq_output * pos_items_emb, dim=-1)  
            neg_score = torch.sum(seq_output * neg_items_emb, dim=-1)  
            loss = self.loss_fct(pos_score, neg_score)
            return loss
        else: 
            test_item_emb = self.item_embedding.weight
            
            logits = torch.matmul(seq_output, test_item_emb.transpose(0, 1))
            loss = self.loss_fct(logits, pos_items)
            return loss

    def predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        test_item = interaction[self.ITEM_ID]
        seq_output = self.forward(item_seq, item_seq_len)
        test_item_emb = self.item_embedding(test_item)
        scores = torch.mul(seq_output, test_item_emb).sum(dim=1)
        return scores

    def full_sort_predict(self, interaction):
        item_seq = interaction[self.ITEM_SEQ]
        item_seq_len = interaction[self.ITEM_SEQ_LEN]
        seq_output = self.forward(item_seq, item_seq_len)
        test_items_emb = self.item_embedding.weight
        scores = torch.matmul(seq_output, test_items_emb.transpose(0, 1))  
        return scores