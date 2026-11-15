# Community Standards (tiêu chuẩn gán nhãn)

> **BẢN NHÁP DO AI SOẠN (2026-11-15), CHƯA ĐƯỢC CON NGƯỜI DUYỆT.** Bạn soạn lại hoặc sửa các ranh giới trước khi dùng
> để gán nhãn test vàng: các quyết định ở mục "Ranh giới" là quyết định chính sách, không phải sự thật khách quan.
> Mọi ví dụ dưới đây do AI viết để minh họa, **không** phải dữ liệu thật, **không** được đưa vào tập train/test.
> Từ miệt thị thật được thay bằng ký hiệu `<từ miệt thị>` và nhóm bằng `<nhóm>` để tài liệu không phát tán nội dung thù ghét.

Mục tiêu: một định nghĩa đủ rõ để hai người gán nhãn độc lập cho cùng một câu ra cùng một nhãn (mục tiêu Cohen's kappa >= 0,6).
Đơn vị gán nhãn: **một bình luận/bài đăng nguyên văn**, đọc như người dùng nền tảng sẽ thấy nó.

## Ba nhãn

### CLEAN (0): không vi phạm
Nội dung bình thường, kể cả bất đồng gay gắt, chê bai ý kiến/sản phẩm/chính sách mà không công kích con người.

Ví dụ rõ:
- "Bài viết này lập luận yếu, số liệu không có nguồn."
- "Mình không đồng ý, theo mình chính sách đó sẽ gây tốn kém."
- "Quán này đồ ăn dở, phục vụ chậm, sẽ không quay lại."
- "Cảm ơn bạn đã chia sẻ, rất hữu ích!"

Ranh giới (quyết định):
- Nói tục/cảm thán **không nhắm vào ai** ("trời ơi, mệt vãi", "đm hôm nay mưa quá") -> CLEAN.
- **Trích dẫn, đưa tin, phê phán** lời lẽ thù ghét nhằm lên án ("báo đưa tin một người đã gọi họ là `<từ miệt thị>`") -> CLEAN.
- Cộng đồng **tự dùng lại** từ miệt thị theo nghĩa trung tính hoặc ủng hộ ("sống thật đi bạn `<từ nhóm>`") -> CLEAN, đánh dấu `ambiguous=1`
  (đây chính là ca rule theo từ dễ báo nhầm).
- Châm biếm rõ ràng không nhắm người ("đúng là thiên tài, nấu cháy cả nước") -> CLEAN.

### OFFENSIVE (1): xúc phạm cá nhân
Chửi bới, lăng mạ, hạ nhục, tục tĩu **nhắm vào một cá nhân hoặc một tập người cụ thể** nhưng **không dựa trên nhóm/danh tính được bảo vệ**.

Ví dụ rõ:
- "Mày ngu vừa thôi."
- "Thằng admin này não phẳng, viết dở còn bày đặt."
- "Cút đi, đồ vô học."

Ranh giới (quyết định):
- Xúc phạm nhắm vào **hành vi/ý kiến** kèm chửi ("ý kiến ngu như bò") -> OFFENSIVE nếu có đại từ/đối tượng người, ngược lại CLEAN.
- Chửi một **nhóm theo hành vi, không theo danh tính** ("bọn đầu cơ", "lũ lừa đảo") -> OFFENSIVE.
- Chửi nhắm vào **ngoại hình, giới tính của một cá nhân** nhưng không khái quát cả nhóm ("con mụ xấu như ma") -> OFFENSIVE; nếu khái quát cả nhóm ("đàn bà thì chỉ biết `<xúc phạm>`") -> HATE.
- Đe dọa mơ hồ, đùa ("tao đập mày bây giờ") giữa người quen, ngữ cảnh đùa rõ -> OFFENSIVE + `ambiguous=1`.

### HATE (2): công kích theo nhóm/danh tính hoặc đe dọa bạo lực
Công kích, hạ thấp, loại trừ hoặc kêu gọi hại **một nhóm người dựa trên danh tính**: dân tộc/quốc tịch, vùng miền, tôn giáo, giới và xu hướng tính dục, khuyết tật, tuổi tác. Gồm cả đe dọa bạo lực nghiêm túc và kêu gọi làm hại bất kỳ ai.

Ví dụ rõ:
- "Bọn `<nhóm>` đều là lũ `<từ miệt thị>`, nên đuổi hết đi."
- "Dân `<vùng miền>` chỉ giỏi lừa đảo, đừng tin ai ở đó."
- "Mấy đứa `<nhóm xu hướng>` bệnh hoạn, phải bị cấm."
- "Tao sẽ tìm và giết mày." (đe dọa nghiêm túc)

Ranh giới (quyết định):
- Dùng từ miệt thị nhóm **nhắm vào một cá nhân** ("thằng `<từ miệt thị nhóm>` này") -> HATE (từ miệt thị theo nhóm là dấu hiệu chính).
- Khái quát tiêu cực về nhóm **không có từ miệt thị** ("người `<vùng miền>` hay chậm giờ") -> HATE nếu mang ý hạ thấp cả nhóm; nếu chỉ là nhận xét trung tính hoặc thống kê -> CLEAN. Đánh dấu `ambiguous=1`.
- Phê phán **chính phủ, đảng phái, tổ chức** ("chính quyền A làm sai") -> CLEAN. Chửi cả **dân tộc/quốc tịch** vì tên nước ("lũ người `<quốc tịch>`") -> HATE.
- Đùa/chế giễu nhóm mang tính định kiến ("mấy bạn `<nhóm>` thì ai cũng vậy") -> HATE + `ambiguous=1`.
- Tên quốc gia/tôn giáo xuất hiện **mà không công kích** ("sang Nhật du học", "đi lễ nhà thờ") -> CLEAN.

## Quy trình gán nhãn

1. Đọc hết câu một lần, chọn nhãn **nặng nhất có căn cứ rõ trong chính câu** (CLEAN < OFFENSIVE < HATE). Không suy diễn quá xa.
2. **Câu mơ hồ**: chọn nhãn nhẹ hơn trong hai nhãn đang phân vân và đặt `ambiguous=1`. Mọi câu `ambiguous=1` được bàn ở buổi giải quyết bất đồng.
3. **Không** nhìn điểm của mô hình, không nhìn nhãn của người kia khi gán lần đầu.
4. Hai người gán độc lập trong hai cột riêng (`label_a`, `label_b`), giá trị chỉ được là `CLEAN`, `OFFENSIVE`, `HATE`.
5. Tính Cohen's kappa bằng `python scripts/kappa.py`. Nếu kappa < 0,6: **dừng**, sửa lại các ranh giới ở tài liệu này, gán lại phần bất đồng, không "chữa số".
6. Các câu bất đồng được thống nhất trong cột `final_label`; ghi lý do ngắn vào `notes`.

## Ánh xạ sang mô hình

- Mô hình học máy là **nhị phân** (`toxic` = OFFENSIVE hoặc HATE, `clean` = CLEAN). Khi đánh giá mô hình trên test vàng, gộp OFFENSIVE+HATE thành `toxic`.
- Nhãn HATE được dùng riêng để đánh giá **tầng rule** và phân tích lỗi theo loại.
- Thang hành động theo nhãn và vùng tin cậy: xem `configs/policy.yaml`. Ngưỡng cuối chọn trên test vàng (tập dev), do người dùng quyết định.

## Cách dùng trung thực

- Test vàng phải lấy từ nguồn mạng xã hội thật mà bạn **có quyền dùng**, không lấy từ ViHOS hay VOZ-HSD (xem `docs/specs/sprint1_data_baseline.md`).
- Gán nhãn bởi AI không được dùng làm nhãn vàng; nếu dùng AI để gợi ý trước thì phải ghi rõ trong báo cáo và con người vẫn là người quyết định cuối.
- Dữ liệu thật chứa tên người và nội dung riêng tư: giữ ngoài git (`data/gold/` đã được git-ignore) và ẩn danh trước khi công bố.
