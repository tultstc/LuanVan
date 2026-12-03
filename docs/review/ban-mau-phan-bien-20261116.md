# Bản mẫu chỉnh luận văn — LV-PB-MAU-01

Mục tiêu: làm rõ mô tả phương pháp bằng đối chiếu mã nguồn và mô phỏng đại số tái lập được. Bản mẫu giữ văn phong của bản thảo hiện tại; các bảng kết quả nhận dạng đã có không được tính lại trong lượt này.

## Phạm vi thay đổi

| Điểm phản biện | Trước | Sau |
| --- | --- | --- |
| #14 — chiều tensor | Đầu ra nhánh dạng T × C được nhân trực tiếp với cổng C × T. | Khai báo hai dạng lưu trữ, chuyển vị đầu ra nhánh trước khi trộn; cập nhật cả công thức và thuật toán. |
| #14 — hồi quy SSM | Tích vector không thể hiện rõ chiều kênh và trạng thái. | Viết theo chỉ số c, n; nêu kích thước các đại lượng. |
| #7 — độ phức tạp | Khẳng định toàn khối tuyến tính theo T dù attention dùng mặt nạ ma trận đầy đủ. | Phân biệt cài đặt hiện tại O(TC² + TCN + T²C) với phương án dạng dải O(TC² + TCN + TWC). |
| #7 — chi phí mỗi tầng | Suy ra tầng 3 đắt gấp bốn chỉ từ số vị trí không gian. | Tách hệ số số chuỗi khỏi chi phí phụ thuộc số kênh của từng tầng. |
| #10 — thông tin thứ tự | Diễn giải attention nhận thông tin SSM gián tiếp ngay trong cùng khối. | Nêu đúng hai nhánh đọc song song cùng đầu vào; mô tả mặt nạ lân cận và thông tin từ backbone. |
| #15 — bản CPU | Gọi bản dự phòng tương đương số học và chậm khoảng 100 lần. | Nêu khác biệt bộ chiếu, hệ số mở rộng và mục đích kiểm tra cấu trúc; bỏ tỷ lệ tốc độ không được đo trong bản mẫu. |

Sửa tương ứng ở phần mở đầu, mục tiêu, bảng hạn chế phương pháp liên quan và kết luận để mô tả chi phí nhất quán. Chỉ sửa docstring của mã mô hình; thuật toán chạy được giữ nguyên. Nguồn phụ lục được đồng bộ theo đúng `thesis/build.sh`.

## Mô phỏng có thể chạy lại

```powershell
python tools/analysis/fgtn_thesis_algebra.py `
  --out build/algebra-results.json `
  --tex thesis/appendix/algebra_check.tex
```

Script chỉ dùng thư viện chuẩn Python. Đầu vào là ma trận số xác định và các độ dài chuỗi 1, 2, 3, 16, 32, 64, 128; không lấy mẫu dữ liệu video.

- 5 kiểm tra công thức trộn có cổng, gồm tái hiện sai chiều và đối chiếu kết quả tính tay.
- 21 trường hợp kiểm đếm mặt nạ, so sánh liệt kê từng cặp với công thức đóng, bao gồm cửa sổ rộng hơn chuỗi.
- Bảng số MAC attention cho T = 16, 32, 64, 128; C = 768; W = 5.
- JSON ghi phạm vi `synthetic_algebra_only` và SHA-256 của mã nguồn được đối chiếu.

Phụ lục mới công bố đúng phạm vi mô phỏng đại số. Các giá trị mAP/AP, độ lệch chuẩn theo seed, FPS và độ trễ cảnh báo của mô hình không được suy ra từ phép mô phỏng này.

## Tiêu chí kiểm và kết quả

| Kiểm tra | Kết quả thực tế |
| --- | --- |
| Mô phỏng | Đạt 5/5 kiểm tra cổng và 21/21 trường hợp mặt nạ; lệnh kết thúc với exit 0. |
| Mã mô hình | Đạt: AST trước/sau giống nhau sau khi loại docstring. Hai tệp Python được kiểm tra cú pháp, exit 0. |
| Nguồn phụ lục | Đạt: cả sáu tệp có SHA-256 khớp nguồn trong `projects/fgtn_ava`. |
| PDF | Đạt: Tectonic exit 0, 94 trang; đã rà hình các trang sửa chính. Giữ 52 cảnh báo có sẵn, không thêm thông điệp cảnh báo mới. |
| Bản gốc | Đạt: hash của 20 đường dẫn WIP và nội dung staged giữ nguyên. Hash nhị phân của index thay đổi trong lúc làm; diff staged trước/sau đều rỗng, không có thay đổi nội dung được stage. |
| Diff | `git diff --check` exit 0; patch riêng của bản mẫu được lưu trong hồ sơ kiểm chứng. |

Kết quả chi tiết, cảnh báo build và số trang được ghi trong `build/ban-mau-phan-bien-20261116/verification.json` ở checkout gốc. Các kiểm tra trên xác nhận phép tính mô phỏng, tính nhất quán của bản sửa và kết quả build tài liệu.

## Giới hạn bàn giao

Đây là bản mẫu cho nhóm công thức, mô tả chi phí và bản CPU. Các điểm về dữ liệu S1/S2, cấu hình của từng lần chạy, nhãn người không vi phạm, AP từng lớp, số liệu theo seed, đánh giá AVA và chức năng cảnh báo được để nguyên để đối soát riêng với dữ liệu gốc. Bản mẫu chưa đóng toàn bộ 20 điểm phản biện.

Không đổi nghiệp vụ, quyền, màn hình, kiến trúc hay hành vi mô hình, nên OpenSpec/change-spec cho thay đổi sản phẩm không áp dụng ở phạm vi này. Không có endpoint, giao diện hay migration bị đổi; các kiểm thử Docker, trình duyệt, tải và dữ liệu thật không phải kiểm chứng cho phép sửa tài liệu này. Không cài dependency mới, không huấn luyện hay gọi suy luận mô hình.

### Đối chiếu với bản sau bảo vệ ngày 03/12/2026

Bản tích hợp giữ các chương đã sửa sau bảo vệ và đưa phần kiểm chứng đại số vào phụ lục. Chạy lại mô phỏng đạt 5/5 kiểm tra cổng và 21/21 trường hợp mặt nạ. Tệp LaTeX do mô phỏng sinh ra khớp với phụ lục trong Git. Sau khi bỏ docstring, cây cú pháp Python của mô hình trùng với phiên bản trên `main` trước khi tích hợp.

Tectonic biên dịch bản tích hợp thành 101 trang. Cả 101 trang đều render được. Log ghi nhận 18 hộp thiếu độ giãn, một hộp tràn và cảnh báo đích liên kết thuật toán trùng. Không có cảnh báo tham chiếu hoặc trích dẫn chưa xác định. Hai bản PDF tác giả đã lưu trong Git có 93 và 97 trang và được giữ để đối chiếu.
