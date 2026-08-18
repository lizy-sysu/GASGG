    # def sx_Oriented(self,rel_pair_idxs,proposals):


    #     objlabel = proposals[0].extra_fields["labels"]
    #     objbox = proposals[0].bbox
    #     img_size = proposals[0].size
    #     print('img_size:', img_size)

    #     head_boxes = objbox[rel_pair_idxs[:, 0]]
    #     tail_boxes = objbox[rel_pair_idxs[:, 1]]
    #     head_labels = objlabel[rel_pair_idxs[:, 0]]
    #     tail_labels = objlabel[rel_pair_idxs[:, 1]]
    #     head_polys = self.get_rotated_box_vertices_p(head_boxes)
    #     tail_polys = self.get_rotated_box_vertices_p(tail_boxes)

    #     fu_pos_label = torch.cat((head_polys, tail_polys, head_labels.unsqueeze(1),tail_labels.unsqueeze(1)), dim=1)

    #     # feature, dist = self.calculate_spatialOriented(head_boxes, tail_boxes, fu_pos_label, img_size)  

    #     batch_size = 1000000  # 设定 batch_size，具体数值可调整
    #     num_samples = head_boxes.shape[0]

    #     if num_samples  > 500000:
    #         sub_losses = []
    #         for start in range(0, num_samples, batch_size):
    #             end = min(start + batch_size, num_samples)
                
    #             head_batch = head_boxes[start:end]
    #             tail_batch = tail_boxes[start:end]
    #             fu_batch = fu_pos_label[start:end]

    #             feature_batch, dist_batch = self.calculate_spatialOriented(head_batch, tail_batch, fu_batch, img_size)
    #             del dist_batch

    #             filter_fea = feature_batch.float()

    #             with torch.no_grad():
    #                     out1 = self.model1(filter_fea)
    #                     outputs2 = self.model2(out1)
    #                     loss1 = self.criterion(out1, filter_fea)
    #                     mean_loss1 = loss1.mean(dim=1)
    #                     loss2 = self.criterion(outputs2, filter_fea)
    #                     mean_loss2 = loss2.mean(dim=1)
    #                     sub_loss = (1/2)*mean_loss1+(1/2)*mean_loss2
    #                     sub_losses.append(sub_loss)
    #                     filter_fea = None  # Set the list element to None to release memory.

    #         # Concatenate the losses from the eight sub-tensors.
    #         loss = torch.cat(sub_losses, dim=0)


    #     else:

    #         chunk_size = 1000   # 5 万一块，显存安全
    #         loss_chunks = []

    #         with torch.no_grad():
    #             for start in range(0, head_boxes.shape[0], chunk_size):
    #                 end = min(start + chunk_size, head_boxes.shape[0])

    #                 feature, _ = self.calculate_spatialOriented(
    #                     head_boxes[start:end],
    #                     tail_boxes[start:end],
    #                     fu_pos_label[start:end],
    #                     img_size
    #                 )

    #                 filter_fea = feature.float()

    #                 # AutoEncoder 分块
    #                 ae_chunks = []
    #                 for fea in torch.split(filter_fea, 512):
    #                     out1 = self.model1(fea)
    #                     out2 = self.model2(out1)

    #                     loss1 = self.criterion(out1, fea).mean(dim=1)
    #                     loss2 = self.criterion(out2, fea).mean(dim=1)
    #                     ae_chunks.append(0.5 * loss1 + 0.5 * loss2)

    #                 loss_chunks.append(torch.cat(ae_chunks, dim=0))

    #                 # 清除缓存
    #                 del feature, filter_fea, out1, out2
    #                 torch.cuda.empty_cache()


    #         # 最终 loss
    #         loss = torch.cat(loss_chunks, dim=0)



        # values, indices = torch.topk(loss, 10000, largest=False)      
        # return [rel_pair_idxs[indices]]

    def sx_Oriented(self, rel_pair_idxs, proposals, topk=10000):
        """
        显存安全的百万级关系对筛选：
        分块计算 loss → 每块取局部 topK → 合并 → 全局 topK
        """

        device = rel_pair_idxs.device

        objlabel = proposals[0].extra_fields["labels"]
        objbox = proposals[0].bbox
        img_size = proposals[0].size

        # 取 head / tail
        head_boxes = objbox[rel_pair_idxs[:, 0]]
        tail_boxes = objbox[rel_pair_idxs[:, 1]]
        head_labels = objlabel[rel_pair_idxs[:, 0]]
        tail_labels = objlabel[rel_pair_idxs[:, 1]]

        # 多边形
        head_polys = self.get_rotated_box_vertices_p(head_boxes)
        tail_polys = self.get_rotated_box_vertices_p(tail_boxes)

        fu_pos_label = torch.cat(
            (head_polys, tail_polys,
            head_labels.unsqueeze(1),
            tail_labels.unsqueeze(1)),
            dim=1
        )

        num_pairs = head_boxes.shape[0]

        # ===============================
        # 核心超参（你可以调）
        # ===============================
        CHUNK_SIZE = 200000      # 每块最多处理 20 万对
        LOCAL_TOPK = 10000       # 每块保留 1 万
        FINAL_TOPK = 10000       # 最终 1 万

        all_topk_losses = []
        all_topk_indices = []

        with torch.no_grad():
            for start in range(0, num_pairs, CHUNK_SIZE):
                end = min(start + CHUNK_SIZE, num_pairs)

                # ===== 1. 计算空间特征 =====
                feature, _ = self.calculate_spatialOriented(
                    head_boxes[start:end],
                    tail_boxes[start:end],
                    fu_pos_label[start:end],
                    img_size
                )

                feature = feature.float()

                # ===== 2. AE loss（再细分防止峰值）=====
                losses_chunk = []
                SUB_BATCH = 2048

                for fea in torch.split(feature, SUB_BATCH):
                    out1 = self.model1(fea)
                    out2 = self.model2(out1)

                    l1 = self.criterion(out1, fea).mean(dim=1)
                    l2 = self.criterion(out2, fea).mean(dim=1)
                    losses_chunk.append(0.5 * l1 + 0.5 * l2)

                loss = torch.cat(losses_chunk, dim=0)

                # ===== 3. chunk 内 topK =====
                k = min(LOCAL_TOPK, loss.numel())
                vals, inds = torch.topk(loss, k, largest=False)

                all_topk_losses.append(vals.cpu())
                all_topk_indices.append((inds + start).cpu())

                # ===== 4. 显存清理 =====
                del feature, losses_chunk, loss, vals, inds, out1, out2
                torch.cuda.empty_cache()

        # ===== 全局 topK =====
        all_losses = torch.cat(all_topk_losses, dim=0)
        all_indices = torch.cat(all_topk_indices, dim=0)

        final_k = min(FINAL_TOPK, all_losses.numel())
        _, final_inds = torch.topk(all_losses, final_k, largest=False)

        keep_idx = all_indices[final_inds].to(device)
        keep_idx = keep_idx.sort()[0]

        selected_pair_idxs = rel_pair_idxs[keep_idx]

        return [selected_pair_idxs], keep_idx
