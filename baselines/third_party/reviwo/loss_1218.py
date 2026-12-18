# (2026-12-18) ReViWo multi-view tokenizer loss for the DMC port: MultiViewViTTrainer.get_loss copied VERBATIM (common/trainers/multiview_trainer.py lines 73-171) into a
# shim class that holds the attributes get_loss reads (model, device, batch_size, camera_num, loss_form, coefficients); the attribute values = configs/config.yaml defaults.
import time
import torch
from .utils_excerpt import normalize_tensor, create_adaptive_weight_map, compute_similarity, WeightedMSELoss

class ReViWoLoss:
    def __init__(self, model, device, config):
        self.model, self.device = model, device
        self.batch_size, self.camera_num, self.loss_form = config.batch_size, config.camera_num, config.loss_form
        self.vq_coef = config.vq_coef
        self.latent_consistency_coef = config.latent_consistency_coef
        self.view_consistency_coef = config.view_consistency_coef
        self.latent_contrastive_coef = config.latent_contrastive_coef
        self.view_contrastive_coef = config.view_contrastive_coef
        self.shuffled_v_coef = config.shuffled_v_coef
        self.shuffled_l_coef = config.shuffled_l_coef
        self.shuffled_vl_coef = config.shuffled_vl_coef

    def get_loss(self, data):
        view_contrastive_loss = 0
        latent_contrastive_loss = 0
        training_time = 0
        start_time = time.time()
        
        _, B, A, C, H, W = data.shape
        assert H == W
        x = (data.reshape(B * A, C, H, W) / 127.5 - 1).to(self.device).float()

        batch_size, camera_num = B, A
        
        z_v, view_embed_loss, z_l, latent_embed_loss, latent_encoding_indices = self.model.encode(x)
        
        y = self.model.decode(z_v, z_l)
        
        shuffle_indices = torch.randperm(self.camera_num)
        shuffled_z_l = z_l.reshape(self.batch_size, self.camera_num, -1)[:, shuffle_indices, :].reshape(self.batch_size * self.camera_num, -1, z_l.shape[-1])
        y_shuffle_l = self.model.decode(z_v, shuffled_z_l)
        
        shuffled_indices_v = torch.randperm(self.batch_size)
        shuffled_z_v = z_v.reshape(self.batch_size, self.camera_num, -1)[shuffled_indices_v, :, :].reshape(self.batch_size * self.camera_num, -1, z_v.shape[-1])
        y_shuffle_v = self.model.decode(shuffled_z_v, z_l)
        y_shuffle_vl = self.model.decode(shuffled_z_v, shuffled_z_l)

        normalized_z_l = normalize_tensor(z_l).reshape(self.batch_size, self.camera_num, -1)
        normalized_z_v = normalize_tensor(z_v).reshape(self.batch_size, self.camera_num, -1)
        
        latent_contrastive_loss = 0
        view_contrastive_loss = 0
        temperature = 0.25
        lower_bound = 0.9
        contrastive_start_time = time.time()
        
        #### View Consistency
        for j in range(self.camera_num):
            for i in range(self.batch_size):
                positive = sum([(compute_similarity(normalized_z_v[i, j], normalized_z_v[i_, j], dim=-1, way="cosine-similarity", lower_bound=lower_bound) / temperature).exp() for i_ in range(self.batch_size) if i_!=i])
                
                negative_state_idxs = [x for x in range(self.camera_num) if x!=j]
                negative = (compute_similarity(normalized_z_v[i:i+1, j:j+1].repeat(self.batch_size, self.camera_num-1, 1), normalized_z_v[:, negative_state_idxs], dim=-1, way="cosine-similarity", lower_bound=lower_bound) / temperature).exp().sum()
                view_contrastive_loss -= (positive / (positive + negative)).log()
        
        
        #### Latent Consistency
        for i in range(self.batch_size):
            for j in range(self.camera_num):
                positive = sum([(compute_similarity(normalized_z_l[i, j], normalized_z_l[i, j_], dim=-1, way="cosine-similarity", lower_bound=lower_bound) / temperature).exp() for j_ in range(self.camera_num) if j_!=j])
                
                negative_state_idxs = [x for x in range(self.batch_size) if x!=i]
                negative = (compute_similarity(normalized_z_l[i:i+1, j:j+1].repeat(self.batch_size-1, self.camera_num, 1), normalized_z_l[negative_state_idxs], dim=-1, way="cosine-similarity", lower_bound=lower_bound) / temperature).exp().sum()
                latent_contrastive_loss -= (positive / (positive + negative)).log()
                    
                
        view_contrastive_loss = view_contrastive_loss / batch_size / camera_num
        latent_contrastive_loss = latent_contrastive_loss / batch_size / camera_num
                
        latent_consistency_loss = torch.mean((torch.mean(normalized_z_l, dim=1, keepdim=True) - normalized_z_l).abs())
        view_consistency_loss = torch.mean((torch.mean(normalized_z_v, dim=0, keepdim=True) - normalized_z_v).abs())
        
        if self.loss_form == "MAE":
            rec_loss = torch.abs(x - y).mean()
            shuffled_l_rec_loss = torch.abs(x - y_shuffle_l).mean()
            shuffled_v_rec_loss = torch.abs(x - y_shuffle_v).mean()
            shuffled_vl_rec_loss = torch.abs(x - y_shuffle_vl).mean()
        elif self.loss_form == "MSE":
            rec_loss = torch.mean((x - y)**2) 
            shuffled_l_rec_loss = torch.mean((x - y_shuffle_l)**2)
            shuffled_v_rec_loss = torch.mean((x - y_shuffle_v)**2)
            shuffled_vl_rec_loss = torch.mean((x - y_shuffle_vl)**2)
        elif self.loss_form == "Weighted_MSE":
            criterion = WeightedMSELoss()
            rec_loss = torch.mean((x - y)**2) 
            shuffled_l_rec_loss = torch.mean((x - y_shuffle_l)**2)
            shuffled_v_rec_loss = torch.mean((x - y_shuffle_v)**2)
            weight_map_shuffle_vl = create_adaptive_weight_map(x, y_shuffle_vl)
            shuffled_vl_rec_loss = criterion(x, y_shuffle_vl, weight_map_shuffle_vl)
        else:
            raise NotImplementedError
        vq_loss = latent_embed_loss.mean() + view_embed_loss.mean()
        loss = rec_loss + self.shuffled_l_coef * shuffled_l_rec_loss + self.shuffled_v_coef * shuffled_v_rec_loss + self.shuffled_vl_coef * shuffled_vl_rec_loss + self.vq_coef * vq_loss + self.latent_consistency_coef * latent_consistency_loss + self.view_consistency_coef * view_consistency_loss + self.latent_contrastive_coef * latent_contrastive_loss + self.view_contrastive_coef * view_contrastive_loss
        
        training_time = time.time() - start_time
        
        return {
            'loss': loss,
            'rec_loss': rec_loss,
            'shuffled_l_rec_loss': shuffled_l_rec_loss,
            'shuffled_v_rec_loss': shuffled_v_rec_loss,
            'shuffled_vl_rec_loss': shuffled_vl_rec_loss,
            'vq_loss': vq_loss,
            'view_consistency_loss': view_consistency_loss,
            'latent_consistency_loss': latent_consistency_loss,
            'view_contrastive_loss': view_contrastive_loss,
            'latent_contrastive_loss': latent_contrastive_loss,
            'training_time': training_time
        }

    
